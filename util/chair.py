'''
Copied from: https://github.com/LisaAnne/Hallucination/blob/master/utils/chair.py

Modified by: Maxlinn

1. adapt calculation of CHAIR-i and CHAIR-s for Python3, supports for both json and jsonl file input.
2. integrate synonyms.txt to make the script standalone.
3. remove machine-translation based metrics BLEU-n, CIDEr, ROGUE
4. add new metric Recall, which represents the node words(i.e. lemmas of objects) coverage overall.
5. add pickle cache mechanism to make it fast for repetitive evaluations.
'''

import os
import sys
import nltk
import json
# from pattern.en import singularize
import inflect
import argparse
import tqdm
import pickle
from collections import defaultdict


# copied from: https://github.com/LisaAnne/Hallucination/blob/master/data/synonyms.txt
synonyms_txt = '''
person, girl, boy, man, woman, kid, child, chef, baker, people, adult, rider, children, baby, worker, passenger, sister, biker, policeman, cop, officer, lady, cowboy, bride, groom, male, female, guy, traveler, mother, father, gentleman, pitcher, player, skier, snowboarder, skater, skateboarder, person, woman, guy, foreigner, child, gentleman, caller, offender, coworker, trespasser, patient, politician, soldier, grandchild, serviceman, walker, drinker, doctor, bicyclist, thief, buyer, teenager, student, camper, driver, solider, hunter, shopper, villager
bicycle, bike, bicycle, bike, unicycle, minibike, trike
car, automobile, van, minivan, sedan, suv, hatchback, cab, jeep, coupe, taxicab, limo, taxi
motorcycle, scooter,  motor bike, motor cycle, motorbike, scooter, moped
airplane, jetliner, plane, air plane, monoplane, aircraft, jet, jetliner, airbus, biplane, seaplane
bus, minibus, trolley
train, locomotive, tramway, caboose
truck, pickup, lorry, hauler, firetruck
boat, ship, liner, sailboat, motorboat, dinghy, powerboat, speedboat, canoe, skiff, yacht, kayak, catamaran, pontoon, houseboat, vessel, rowboat, trawler, ferryboat, watercraft, tugboat, schooner, barge, ferry, sailboard, paddleboat, lifeboat, freighter, steamboat, riverboat, battleship, steamship
traffic light, street light, traffic signal, stop light, streetlight, stoplight
fire hydrant, hydrant
stop sign
parking meter
bench, pew
bird, ostrich, owl, seagull, goose, duck, parakeet, falcon, robin, pelican, waterfowl, heron, hummingbird, mallard, finch, pigeon, sparrow, seabird, osprey, blackbird, fowl, shorebird, woodpecker, egret, chickadee, quail, bluebird, kingfisher, buzzard, willet, gull, swan, bluejay, flamingo, cormorant, parrot, loon, gosling, waterbird, pheasant, rooster, sandpiper, crow, raven, turkey, oriole, cowbird, warbler, magpie, peacock, cockatiel, lorikeet, puffin, vulture, condor, macaw, peafowl, cockatoo, songbird
cat, kitten, feline, tabby
dog, puppy, beagle, pup, chihuahua, schnauzer, dachshund, rottweiler, canine, pitbull, collie, pug, terrier, poodle, labrador, doggie, doberman, mutt, doggy, spaniel, bulldog, sheepdog, weimaraner, corgi, cocker, greyhound, retriever, brindle, hound, whippet, husky
horse, colt, pony, racehorse, stallion, equine, mare, foal, palomino, mustang, clydesdale, bronc, bronco
sheep, lamb, ram, lamb, goat, ewe
cow, cattle, oxen, ox, calf, cattle, holstein, heifer, buffalo, bull, zebu, bison 
elephant
bear, panda
zebra
giraffe
backpack, knapsack
umbrella
handbag, wallet, purse, briefcase
tie, bow, bow tie
suitcase, suit case, luggage
frisbee
skis, ski
snowboard
sports ball, ball
kite
baseball bat
baseball glove
skateboard
surfboard, longboard, skimboard, shortboard, wakeboard
tennis racket, racket
bottle
wine glass
cup
fork
knife, pocketknife, knive
spoon
bowl, container
banana
apple
sandwich, burger, sub, cheeseburger, hamburger
orange
broccoli
carrot
hot dog
pizza
donut, doughnut, bagel
cake,  cheesecake, cupcake, shortcake, coffeecake, pancake
chair, seat, stool
couch, sofa, recliner, futon, loveseat, settee, chesterfield 
potted plant, houseplant
bed
dining table, table, desk
toilet, urinal, commode, toilet, lavatory, potty
tv, monitor, televison, television
laptop, computer, notebook, netbook, lenovo, macbook, laptop computer
mouse
remote
keyboard
cell phone, mobile phone, phone, cellphone, telephone, phon, smartphone, iPhone
microwave
oven, stovetop, stove, stove top oven
toaster
sink
refrigerator, fridge, fridge, freezer
book
clock
vase
scissors
teddy bear, teddybear
hair drier, hairdryer
toothbrush
'''


def combine_coco_captions(annotation_path):

    # 合并 COCO train/val 的 caption 标注

    if not os.path.exists('%s/captions_%s2014.json' %(annotation_path, 'val')):
        raise Exception("Please download MSCOCO caption annotations for val set")
    if not os.path.exists('%s/captions_%s2014.json' %(annotation_path, 'train')):
        raise Exception("Please download MSCOCO caption annotations for train set")

    # 读取 val/train 两份 caption 标注
    val_caps = json.load(open('%s/captions_%s2014.json' %(annotation_path, 'val')))
    # print(f"Total caption annotations in val set: {len(val_caps['annotations'])}") # 打印 caption 标注数量，检查是否正确读取
    # print(val_caps['annotations'][0:5]) # 打印第一条 caption 标注，检查格式
    train_caps = json.load(open('%s/captions_%s2014.json' %(annotation_path, 'train')))
    # 合并 images 与 annotations，保留 train 的 meta 信息
    all_caps = {'info': train_caps['info'],
                'licenses': train_caps['licenses'],
                'images': val_caps['images'] + train_caps['images'],
                'annotations': val_caps['annotations'] + train_caps['annotations']}

    return all_caps 

def combine_coco_instances(annotation_path):

    # 合并 COCO train/val 的 instance 标注

    if not os.path.exists('%s/instances_%s2014.json' %(annotation_path, 'val')):
        raise Exception("Please download MSCOCO instance annotations for val set")
    if not os.path.exists('%s/instances_%s2014.json' %(annotation_path, 'train')):
        raise Exception("Please download MSCOCO instance annotations for train set")

    # 读取 val/train 两份 instance 标注
    val_instances = json.load(open('%s/instances_%s2014.json' %(annotation_path, 'val')))
    train_instances = json.load(open('%s/instances_%s2014.json' %(annotation_path, 'train')))
    # 合并 images 与 annotations，保留 train 的 meta 信息
    all_instances = {'info': train_instances['info'],
                     'licenses': train_instances['licenses'],
                     'type': train_instances['licenses'],
                     'categories': train_instances['categories'],
                     'images': train_instances['images'] + val_instances['images'],
                     'annotations': val_instances['annotations'] + train_instances['annotations']}

    return all_instances 

class CHAIR(object):

    def __init__(self, coco_path):

    # 每张图像对应的真实物体集合（先用 list，后面去重成 set）

        self.imid_to_objects = defaultdict(list) # later become a dict of sets
        # print(self.imid_to_objects)
        self.coco_path = coco_path

        # 读取同义词表，构建“同义词 -> 标准物体名”的映射
        synonyms = synonyms_txt.splitlines()
        print(f"Total synonym lines: {len(synonyms)}") # 打印同义词行数，检查是否正确读取
        synonyms = [s.strip().split(', ') for s in synonyms]
        synonyms = synonyms[1:]  #去除第一行空格
        # print(synonyms[:2]) # 打印前 5 行同义词表，检查格式

        # mscoco_objects 会包含“标准物体名 + 其所有同义词”
        self.mscoco_objects = [] # mscoco objects and all synonyms
        self.inverse_synonym_dict = {}
        for synonym in synonyms:
            # synonym[0] 作为标准物体名
            self.mscoco_objects.extend(synonym)
            for s in synonym:
                # 每个同义词都映射到标准物体名
                self.inverse_synonym_dict[s] = synonym[0]

        # # 调试：打印部分同义词到标准物体名的映射
        # for sample in list(self.inverse_synonym_dict.items())[:10]:
        #     print(sample)
        #     print(f"synonym_map: {sample[0]} -> {sample[1]}")
        
        # MSCOCO 中常见的“二词短语”，按一个词处理
        coco_double_words = ['motor bike', 'motor cycle', 'air plane', 'traffic light', 'street light', 'traffic signal', 'stop light', 'fire hydrant', 'stop sign', 'parking meter', 'suit case', 'sports ball', 'baseball bat', 'baseball glove', 'tennis racket', 'wine glass', 'hot dog', 'cell phone', 'mobile phone', 'teddy bear', 'hair drier', 'potted plant', 'bow tie', 'laptop computer', 'stove top oven', 'hot dog', 'teddy bear', 'home plate', 'train track']
        
        # MSCOCO 的特殊规则，避免误触发
        # qualifiers like 'baby' or 'adult' animal will lead to a false fire for the MSCOCO object 'person'.  'baby bird' --> 'bird'.
        animal_words = ['bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'animal', 'cub']
        # qualifiers like 'passenger' vehicle will lead to a false fire for the MSCOCO object 'person'.  'passenger jet' --> 'jet'.
        vehicle_words = ['jet', 'train']
        
        # 二词短语映射表：双词 -> 规范词
        
        # 初始化双词映射表
        self.double_word_dict = {}
        for double_word in coco_double_words:
            # 常见双词短语保持原样
            self.double_word_dict[double_word] = double_word
        for animal_word in animal_words:
            # baby/adult animal 归一化为动物词
            self.double_word_dict['baby %s' %animal_word] = animal_word
            self.double_word_dict['adult %s' %animal_word] = animal_word
        for vehicle_word in vehicle_words:
            # passenger vehicle 归一化为交通工具词
            self.double_word_dict['passenger %s' %vehicle_word] = vehicle_word
        # 若出现 bow tie/toilet seat 等，强制映射到更合理的 MSCOCO 物体
        self.double_word_dict['bow tie'] = 'tie'
        self.double_word_dict['toilet seat'] = 'toilet'
        self.double_word_dict['wine glas'] = 'wine glass'

        # 构建图像 -> 真实物体集合
        self.get_annotations()

    def _load_generated_captions_into_evaluator(self, cap_file, image_id_key, caption_key):

        '''
        Meant to save time so imid_to_objects does not always need to be recomputed.
        '''
        # 读取生成的 caption 文件并缓存到评估器中
        # caps: caption 列表；eval_imids: 对应 image_id 列表
        self.caps, self.eval_imids = load_generated_captions(cap_file, image_id_key, caption_key)
        assert len(self.caps) == len(self.eval_imids)
        
    def caption_to_words(self, caption):
    
        '''
        Input: caption
        Output: MSCOCO words in the caption
        '''
    
        # singular_noun 返回 False 表示已是单数，保留原词以避免 bool 混入
        # 标准预处理：分词 + 小写
        words = nltk.word_tokenize(caption.lower())
        # words = [singularize(w) for w in words]
        # 统一成单数形式（例如 dogs -> dog）
        p = inflect.engine()
        words = [p.singular_noun(w) or w for w in words]
        
        # 合并双词短语
        # idxs 记录的是“原始词序中的索引”，方便定位幻觉词位置
        i = 0
        double_words = []
        idxs = []
        while i < len(words):
           idxs.append(i) 
           double_word = ' '.join(words[i:i+2])
           if double_word in self.double_word_dict: 
               # 命中双词短语：合并为一个词
               double_words.append(self.double_word_dict[double_word])
               i += 2
           else:
               # 普通词：原样保留
               double_words.append(words[i])
               i += 1
        words = double_words
    
        # toilet seat 不应触发 chair（如“the seat of the toilet”）
        if ('toilet' in words) & ('seat' in words): words = [word for word in words if word != 'seat']
    
        # 只保留 COCO 物体词，并映射到标准物体名
        # 仅保留属于 MSCOCO 物体词表的词，同时保留其原始索引
        idxs = [idxs[idx] for idx, word in enumerate(words) \
                if word in set(self.mscoco_objects)]
        words = [word for word in words if word in set(self.mscoco_objects)]
        node_words = []
        for word in words:
            # 归一化为标准物体名（node word）
            node_words.append(self.inverse_synonym_dict[word])
        #return all the MSCOCO objects in the caption
        return words, node_words, idxs, double_words

    def get_annotations_from_segments(self):
        '''
        Add objects taken from MSCOCO segmentation masks
        '''

        # 从 instance 标注中提取每张图像包含的物体
        # 加载 COCO instance 标注（train+val）
        coco_segments = combine_coco_instances(self.coco_path)
        segment_annotations = coco_segments['annotations']
       
        # 建立 category id -> 物体名 的映射
        id_to_name = {} #dict with id to synsets 
        for cat in coco_segments['categories']:
            id_to_name[cat['id']] = cat['name']

        for i, annotation in enumerate(segment_annotations):
            sys.stdout.write("\rGetting annotations for %d/%d segmentation masks" 
                              %(i, len(segment_annotations)))
            imid = annotation['image_id']
            
            # 统一为标准物体名
            node_word = self.inverse_synonym_dict[id_to_name[annotation['category_id']]]  
            self.imid_to_objects[imid].append(node_word)
            # print(self.imid_to_objects[imid])

            # # 调试：展示 category_id -> name -> node_word 的关系
            # if i < 5:
            #     print('cat:\n',cat,"annotation:\n",annotation)
            #     cat_id = annotation['category_id']
            #     cat_name = id_to_name[cat_id]
            #     print(f"debug: category_id={cat_id}, name={cat_name}, node_word={node_word}")
        print("\n")

    def get_annotations_from_captions(self):
        '''
        Add objects taken from MSCOCO ground truth captions 
        '''

        # 从 caption 标注中抽取物体词
        # 加载 COCO caption 标注（train+val）
        coco_caps = combine_coco_captions(self.coco_path)
        caption_annotations = coco_caps['annotations']

        for i, annotation in enumerate(caption_annotations):
            sys.stdout.write('\rGetting annotations for %d/%d ground truth captions' 
                              %(i, len(coco_caps['annotations'])))
            imid = annotation['image_id']
            
            # 解析 caption 得到物体词（标准物体名）
            _, node_words, _, _ = self.caption_to_words(annotation['caption'])
            # note here is update, so call get_annotations_from_segments first
            self.imid_to_objects[imid].extend(node_words)
        print("\n")

    def get_annotations(self):

        '''
        Get annotations from both segmentation and captions.  Need both annotation types for CHAIR metric.
        '''
        
        # 先用 segmentation，再补充 caption
        self.get_annotations_from_segments() 
        self.get_annotations_from_captions()
        # 去重得到 set
        for imid in self.imid_to_objects:
            self.imid_to_objects[imid] = set(self.imid_to_objects[imid])

    def compute_chair(self, cap_file, image_id_key, caption_key):
        '''
        Given ground truth objects and generated captions, determine which sentences have hallucinated words.
        '''
        # 加载生成的 caption
        self._load_generated_captions_into_evaluator(cap_file, image_id_key, caption_key)
        
        # 减少属性访问开销
        imid_to_objects = self.imid_to_objects
        caps = self.caps
        eval_imids = self.eval_imids
 
        # 统计整体指标
        num_caps = 0.
        num_hallucinated_caps = 0.
        hallucinated_word_count = 0.
        coco_word_count = 0.
        
        # add: Recall 相关统计
        num_recall_gt_objects = 0.
        num_gt_objects = 0.

        # 逐句输出结构
        output = {'sentences': []} 
        
        # 逐条 caption 评估
        for i in tqdm.trange(len(caps)):
            cap :str = caps[i]
            imid :int = eval_imids[i]
    
            # 解析 caption 中的物体词及其标准化结果
            words, node_words, idxs, raw_words = self.caption_to_words(cap) 
 
            # 当前图像的 GT 物体集合
            gt_objects = imid_to_objects[imid]
            cap_dict = {'image_id': imid, 
                        'caption': cap,
                        'mscoco_hallucinated_words': [],
                        'mscoco_gt_words': list(gt_objects),
                        'mscoco_generated_words': list(node_words),
                        'mscoco_generated_words_dedup': list(dict.fromkeys(node_words)),
                        'hallucination_idxs': [], 
                        'raw_words': raw_words,
                        'words': words 
                        }

            # add:
            cap_dict['metrics'] = {'CHAIRs': 0,
                                   'CHAIRi': 0,
                                   'Recall': 0}

            # 统计词级幻觉
            coco_word_count += len(node_words) 
            hallucinated = False
            
            # 统计召回到的 GT 物体
            recall_gt_objects = set()
            for word, node_word, idx in zip(words, node_words, idxs):
                if node_word not in gt_objects:
                    # 该词不在 GT 中 => 幻觉
                    hallucinated_word_count += 1 
                    cap_dict['mscoco_hallucinated_words'].append((word, node_word))
                    cap_dict['hallucination_idxs'].append(idx)
                    hallucinated = True
                else:
                    # 该词命中 GT
                    recall_gt_objects.add(node_word)

                # 统计句级幻觉
                num_caps += 1
            if hallucinated:
               num_hallucinated_caps += 1
            
            # 更新整体召回统计
            num_gt_objects += len(gt_objects)
            num_recall_gt_objects += len(recall_gt_objects)
    
            # CHAIR-s：句子是否存在幻觉（0/1）
            cap_dict['metrics']['CHAIRs'] = int(hallucinated)
            cap_dict['metrics']['CHAIRi'] = 0.
            cap_dict['metrics']['Recall'] = 0.
            
            # 计算 CHAIR-i（词级幻觉比例）
            if len(words) > 0:
                cap_dict['metrics']['CHAIRi'] = len(cap_dict['mscoco_hallucinated_words'])/float(len(words))
            
            # 计算 Recall（覆盖率）
            if len(gt_objects) > 0:
                cap_dict['metrics']['Recall'] = len(recall_gt_objects) / len(gt_objects)

            output['sentences'].append(cap_dict)

        # 汇总整体指标
        # CHAIR-s：幻觉句子比例；CHAIR-i：幻觉词比例
        chair_s = (num_hallucinated_caps/num_caps)
        chair_i = (hallucinated_word_count/coco_word_count)

        # Recall：覆盖到的 GT 物体比例
        recall = num_recall_gt_objects / num_gt_objects

        output['overall_metrics'] = {'CHAIRs': chair_s,
                                     'CHAIRi': chair_i,
                                     'Recall': recall}

        return output 

    def compute_hallucinations(self, imid, cap):        
        imid_to_objects = self.imid_to_objects
     
        # 解析 caption 里的物体词
        words, node_words, idxs, raw_words = self.caption_to_words(cap) 

        # 当前图像的 GT 物体集合
        gt_objects = imid_to_objects[imid]
        cap_dict = {
            'mscoco_hallucinated_words': [],
            'mscoco_gt_words': list(gt_objects),
            'mscoco_generated_words': list(node_words),
            'hallucination_idxs': [], 
            'hallucinated_words': 0,
            'recall_words': [],
            'recall_idxs': [],
        }

        for word, node_word, idx in zip(words, node_words, idxs):
            if node_word not in gt_objects:
                # 词不在 GT 中 => 幻觉
                cap_dict['hallucinated_words'] += 1
                cap_dict['mscoco_hallucinated_words'].append((word, node_word))
                cap_dict['hallucination_idxs'].append(idx)
            else:
                # 词在 GT 中 => 命中
                cap_dict['recall_words'].append((word, node_word))
                cap_dict['recall_idxs'].append(idx)
        
        return cap_dict
    
def load_generated_captions(cap_file, image_id_key:str, caption_key:str):
    # 读取生成的 caption（jsonl）
    # 每行一个 dict
    # ext 预留给 json/jsonl 分支；当前固定按 jsonl 读取
    ext = os.path.splitext(cap_file)[-1]
    with open(cap_file, "r") as f:
        caps = [json.loads(line) for line in f]
    # if ext == '.json':
    #     caps = json.load(open(cap_file))
    # elif ext == '.jsonl':
    #     caps = [json.loads(s) for s in open(cap_file)]
    # else:
    #     raise ValueError(f'Unspported extension {ext} for cap_file: {cap_file}')
    
    # 图像 id 列表
    imids = [obj[image_id_key] for obj in caps]
    
    # caption 列表
    caps = [obj[caption_key] for obj in caps]
       
    return caps, imids

def save_hallucinated_words(save_path, cap_dict): 
    # 保存评估结果为 json
    with open(save_path, 'w') as f:
        json.dump(cap_dict, f, indent=2, ensure_ascii=False)

def print_metrics(hallucination_cap_dict, quiet=False):
    # 打印整体指标（百分比）
    sentence_metrics = hallucination_cap_dict['overall_metrics']
    
    for k, v in sentence_metrics.items():
        k_str = str(k).ljust(10)
        v_str = f'{v * 100:.01f}'
        print(k_str, v_str, sep=': ')
 
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    
    # 生成 caption 的输入文件（jsonl：每行一个 dict）
    parser.add_argument("--cap_file", type=str, default='/workspace/glsim/generated_captions.jsonl',
                        help="path towards json or jsonl saving image ids and their captions in list of dict.")
    
    # jsonl 中图像 id 的字段名
    parser.add_argument("--image_id_key", type=str, default="image_id",
                        help="in each dict of cap_file, which key stores image id of coco.")
    
    # jsonl 中 caption 的字段名
    parser.add_argument("--caption_key", type=str, default="caption",
                        help="in each dict of cap_file, which key stores caption of the image.")
    
    # 缓存的 evaluator（pickle），用于加速
    parser.add_argument("--cache", type=str, default="/workspace/glsim/chair.pkl",
                        help="pre inited CHAIR evaluator object, for fast loading.")
    
    # COCO 标注路径（仅在重建 evaluator 时使用）
    parser.add_argument("--coco_path", type=str, default='/workspace/haloscope/annotations',
                        help="only use for regenerating CHAIR evaluator object, will be ignored if uses cached evaluator.")
    
    # 是否保存详细结果（json）
    parser.add_argument("--save_path", type=str, default="./chair_results.json",
                        help="saving CHAIR evaluate and results to json, useful for debugging the caption model.")

    # 仅构建并缓存 evaluator，不做评估
    parser.add_argument("--build_cache_only", action="store_true",
                        help="only build and cache the CHAIR evaluator, skip evaluation.")
    
    # 解析命令行参数
    args = parser.parse_args()

    # 作为脚本运行时，确保项目根目录在 sys.path 中，便于 util.chair 可被导入
    project_root = os.path.dirname(os.path.dirname(__file__))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    
    # 优先加载缓存的评估器
    if args.cache and os.path.exists(args.cache):
        evaluator = pickle.load(open(args.cache, 'rb'))
        print(f"loaded evaluator from cache: {args.cache}")
    else:
        print(f"cache not setted or not exist yet, building from scratch...")
        # 缓存不存在时，从 util.chair 模块重建评估器
        # 这样 pickle 记录的类路径就是 util.chair.CHAIR
        import importlib
        chair_mod = importlib.import_module("util.chair")
        evaluator = chair_mod.CHAIR(args.coco_path)
        pickle.dump(evaluator, open(args.cache, 'wb'))
        print(f"cached evaluator to: {args.cache}")

    if not args.build_cache_only:
        # 计算 CHAIR 指标
        cap_dict = evaluator.compute_chair(args.cap_file, args.image_id_key, args.caption_key) 
        
        # 输出总体指标
        print_metrics(cap_dict)
        
        # 可选保存详细结果
        if args.save_path:
            save_hallucinated_words(args.save_path, cap_dict)