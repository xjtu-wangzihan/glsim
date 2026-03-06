import argparse
import json
import os
import random

import torch
from PIL import Image
from tqdm import tqdm

from lvlm.LLaVA import LLaVA


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lvlm", type=str, default="llava-1.5-7b-hf")
    parser.add_argument("--coco_jsonl", type=str, default="coco_ground_truth.jsonl")
    parser.add_argument("--image_dir", type=str, default="/workspace/haloscope/val2014")
    parser.add_argument("--out_file", type=str, default="generated_captions.jsonl")
    parser.add_argument("--question", type=str, default="Describe the given image in detail.")
    parser.add_argument("--max_tokens", type=int, default=512)
    # parser.add_argument("--temp", type=float, default=0.1)
    parser.add_argument("--num_data", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def generate_caption(lvlm, image, question, args):
    if isinstance(image, str):
        image = Image.open(image).convert("RGB")

    conversation = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text", 
                    "text": question
                },
                {
                    "type": "image"
                }
            ]
        }
    ]

    prompt = lvlm.processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = lvlm.processor(images=image, text=prompt, return_tensors="pt").to("cuda")

    with torch.no_grad():
        output = lvlm.model.generate(
            **inputs,
            max_new_tokens=args.max_tokens,
            do_sample=False,
            num_beams =1,
            # temperature=args.temp,
            return_dict_in_generate=True,
            output_scores=True
        )

    output_ids = output.sequences[0]
    caption = (
        lvlm.processor.decode(output_ids, skip_special_tokens=True)
        .split("ASSISTANT: ")[-1]
        .strip()
    )
    return caption


def main():
    args = parse_args()
    random.seed(args.seed)

    lvlm = LLaVA(args.lvlm)

    with open(args.coco_jsonl, "r") as f:
        coco_data = [json.loads(line) for line in f]

    if args.num_data > 0:
        coco_data = random.sample(coco_data, min(args.num_data, len(coco_data)))

    os.makedirs(os.path.dirname(args.out_file) or ".", exist_ok=True)

    with open(args.out_file, "w") as out_f:
        for entry in tqdm(coco_data, desc="Generating captions"):
            image_filename = entry.get("image")
            image_id = entry.get("image_id")
            if not image_filename or image_id is None:
                continue

            image_path = os.path.join(args.image_dir, image_filename)
            if not os.path.exists(image_path):
                continue

            caption = generate_caption(lvlm, image_path, args.question, args)
            print(f"image_id={image_id} caption={caption}")
            out_obj = {
                "image_id": image_id,
                "image": image_filename,
                "caption": caption,
            }
            out_f.write(json.dumps(out_obj, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
