import zipfile, json, collections, os

BASE = r"C:\Users\eness\Desktop\flower\staj\fishlens_raw\data"

def load(split):
    z = zipfile.ZipFile(os.path.join(BASE, f"{split}.zip"))
    return json.loads(z.read("_annotations.coco.json"))

def prefixes(ann):
    # Roboflow dosya adi: <kaynak>_jpg.rf.<hash>.jpg
    return {im["file_name"].split(".rf.")[0] for im in ann["images"]}

tr, va, te = load("train"), load("valid"), load("test")

p_tr, p_va, p_te = prefixes(tr), prefixes(va), prefixes(te)
print("kaynak sayisi  train:", len(p_tr), "valid:", len(p_va), "test:", len(p_te))
print("train-valid kesisim:", len(p_tr & p_va))
print("train-test  kesisim:", len(p_tr & p_te))

# goruntu basina kac FARKLI kategori var (etiket indirgeme icin)
img_cats = collections.defaultdict(set)
for an in tr["annotations"]:
    img_cats[an["image_id"]].add(an["category_id"])
dist = collections.Counter(len(v) for v in img_cats.values())
print("farkli kategori sayisi dagilimi:", dict(dist))
print("tek kategorili oran:", round(100*dist[1]/sum(dist.values()), 1), "%")

sizes = collections.Counter((im["width"], im["height"]) for im in tr["images"])
print("boyutlar:", sizes.most_common(5))