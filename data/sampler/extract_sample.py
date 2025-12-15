"""
    提取2000张图片相关的问题和图信息。
    输出 gqa_sample_questions.json & gqa_sample_scenes.json
"""
import json 
import random 

random.seed(42)

gpa_questions_path = "data/VQA/train_balanced_questions.json"
gpa_scene_graph_path = "data/VQA/train_sceneGraphs.json"
vg_scene_graph_path = 'visualgenome/scene_graphs.json'

# 加载GQA问答和场景图
with open(gpa_questions_path) as f:
    gqa_questions = json.load(f)

with open(gpa_scene_graph_path) as f:
    gqa_scenes = json.load(f)

print("read.")
all_image_ids = list(gqa_scenes.keys())
sample_size = 2000
sample_ids = random.sample(all_image_ids, sample_size)

sample_questions = {qid: gqa_questions[qid] for qid in gqa_questions if gqa_questions[qid]['imageId'] in sample_ids}
sample_scenes = {img_id: gqa_scenes[img_id] for img_id in sample_ids}

with open('gqa_sample_questions.json', 'w') as f:
    json.dump(sample_questions, f)

with open('gqa_sample_scenes.json', 'w') as f:
    json.dump(sample_scenes, f)

print(f"Extracted {len(sample_ids)} images, {len(sample_questions)} questions.")


