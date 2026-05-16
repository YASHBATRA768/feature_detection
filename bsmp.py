import cv2
import os
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as T
from collections import deque


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

INPUT_SIZE = (128, 128)

COSINE_THRESHOLD = 0.80

MIN_ORB_MATCHES = 15
RATIO_TEST = 0.75

RANSAC_REPROJ_THRESH = 5.0
MIN_INLIERS = 10

TEMP_WINDOW = 5
TEMP_REQUIRED = 3

DATASET_PATH = "/content/Auburn_1"



mobilenet = models.mobilenet_v2(pretrained=True)

model = torch.nn.Sequential(
    mobilenet.features,
    torch.nn.AdaptiveAvgPool2d((1, 1))
)

model.eval().to(DEVICE)

transform = T.Compose([
    T.ToPILImage(),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])



def preprocess(image):
    img = cv2.resize(image, INPUT_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def get_embedding(img):

    x = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        emb = model(x)

    emb = emb.squeeze().flatten()

    emb = emb / torch.norm(emb)

    return emb.cpu().numpy()

def augment(image):

    images = [image]

    h, w = image.shape[:2]

    # rotations
    for angle in [-30, -15, 15, 30]:

        M = cv2.getRotationMatrix2D(
            (w // 2, h // 2),
            angle,
            1
        )

        rotated = cv2.warpAffine(image, M, (w, h))

        images.append(rotated)

    # brightness
    for alpha in [0.8, 1.2]:

        bright = cv2.convertScaleAbs(
            image,
            alpha=alpha
        )

        images.append(bright)

    # crop zoom
    crop = image[
        int(h * 0.1):int(h * 0.9),
        int(w * 0.1):int(w * 0.9)
    ]

    crop = cv2.resize(crop, (w, h))

    images.append(crop)

    return images


orb = cv2.ORB_create(nfeatures=1000)

bf = cv2.BFMatcher(cv2.NORM_HAMMING)



def build_seed_database(classes):

    seed_db = {}

    for cls in classes:

        folder = os.path.join(DATASET_PATH, cls)

        files = os.listdir(folder)[:3]

        class_entries = []

        for f in files:

            path = os.path.join(folder, f)

            img = cv2.imread(path)

            if img is None:
                continue

            augmented = augment(img)

            for aug in augmented:

                # ---------- embedding ----------
                emb = get_embedding(preprocess(aug))

                # ---------- ORB ----------
                gray = cv2.cvtColor(aug, cv2.COLOR_BGR2GRAY)

                kp, des = orb.detectAndCompute(gray, None)

                if des is None:
                    continue

                class_entries.append({
                    "embedding": emb,
                    "image": aug,
                    "kp": kp,
                    "des": des
                })

        seed_db[cls] = class_entries

    return seed_db



def cnn_match(frame_emb, seed_db):

    best_cls = None
    best_score = -1
    best_entry = None

    for cls, entries in seed_db.items():

        for entry in entries:

            score = np.dot(
                frame_emb,
                entry["embedding"]
            )

            if score > best_score:

                best_score = score
                best_cls = cls
                best_entry = entry

    return best_cls, best_score, best_entry



def orb_homography_match(query_img, seed_entry):

    gray_query = cv2.cvtColor(
        query_img,
        cv2.COLOR_BGR2GRAY
    )

    kp1, des1 = orb.detectAndCompute(
        gray_query,
        None
    )

    if des1 is None:
        return False, 0, 0

    kp2 = seed_entry["kp"]
    des2 = seed_entry["des"]

    if des2 is None:
        return False, 0, 0



    matches = bf.knnMatch(des1, des2, k=2)

    good = []

    for pair in matches:

        if len(pair) < 2:
            continue

        m, n = pair

        if m.distance < RATIO_TEST * n.distance:
            good.append(m)

    if len(good) < MIN_ORB_MATCHES:
        return False, len(good), 0


    src_pts = np.float32([
        kp1[m.queryIdx].pt
        for m in good
    ]).reshape(-1, 1, 2)

    dst_pts = np.float32([
        kp2[m.trainIdx].pt
        for m in good
    ]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(
        src_pts,
        dst_pts,
        cv2.RANSAC,
        RANSAC_REPROJ_THRESH
    )

    if H is None or mask is None:
        return False, len(good), 0

    inliers = int(mask.sum())

    valid = inliers >= MIN_INLIERS

    return valid, len(good), inliers



class TemporalFilter:

    def __init__(self):

        self.buffer = deque(maxlen=TEMP_WINDOW)

    def update(self, hit):

        self.buffer.append(hit)

        confirmed = (
            sum(self.buffer)
            >= TEMP_REQUIRED
        )

        return confirmed



classes = [
    "crater",
    "bright dune"
]

print("Building seed database...")

seed_db = build_seed_database(classes)

print("Seed database ready.")

temporal = TemporalFilter()


test_class = "crater"

folder = os.path.join(
    DATASET_PATH,
    test_class
)

files = os.listdir(folder)[5:15]

for f in files:

    path = os.path.join(folder, f)

    img = cv2.imread(path)

    if img is None:
        continue


    emb = get_embedding(
        preprocess(img)
    )



    best_cls, best_score, best_entry = cnn_match(
        emb,
        seed_db
    )


    if best_score < COSINE_THRESHOLD:

        print(f"{f} -> REJECTED (low cosine)")
        continue



    orb_valid, orb_matches, inliers = orb_homography_match(
        img,
        best_entry
    )


    is_match = orb_valid

    confirmed = temporal.update(is_match)



    print("=" * 60)

    print(f"FILE: {f}")

    print(f"PREDICTED CLASS : {best_cls}")

    print(f"COSINE SCORE    : {best_score:.3f}")

    print(f"ORB MATCHES     : {orb_matches}")

    print(f"HOMOGRAPHY INLIERS : {inliers}")

    print(f"MATCH VALID     : {is_match}")

    print(f"TEMP CONFIRMED  : {confirmed}")