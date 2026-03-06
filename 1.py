from pycocotools.coco import COCO

ann_file = '/workspace/haloscope/annotations/captions_val2014.json'
coco = COCO(ann_file)

# 列出所有 image ids
img_ids = coco.getImgIds()
print(f"Total images: {len(img_ids)}")
# 获取某张图信息与对应 captions
img_id = img_ids[0]
img_info = coco.loadImgs(img_id)[0]          # 包含 file_name, height, width
print(f"Image info: {img_info}")
ann_ids = coco.getAnnIds(imgIds=img_id)
print(f"Annotation IDs for image {img_id}: {ann_ids}")
anns = coco.loadAnns(ann_ids)                # anns 是若干含 'caption' 的 dict
print(f"Annotations for image {img_id}: {anns}")
captions = [a['caption'] for a in anns]
print(f"Captions for image {img_id}: {captions}")