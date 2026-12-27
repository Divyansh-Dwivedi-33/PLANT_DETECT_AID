# PlantX (`PLANT_DETECT_AID`)

I built PlantX to make cotton leaf disease checks quick and practical. You upload a leaf photo, get a diagnosis across 9 conditions, and can ask follow-up questions about treatment or irrigation right on the same page.

Under the hood, I experimented with a Swin Transformer for accuracy benchmarking and exported a lightweight MobileNetV3-Small model to ONNX so it runs fast and works well in constrained environments.

- Repo → https://github.com/Divyansh-Dwivedi-33/PLANT_DETECT_AID
- Live App → https://plantx-dun.vercel.app/
- Author → Divyansh Dwivedi , B.Tech CSE (AI/ML), Bennett University

## Features

- Leaf scan — Upload a `JPG`, `PNG`, or `WEBP` (up to 8 MB) of a single cotton leaf to get a quick prediction across 9 conditions.
- Field-tested numbers — Hits 96.6% accuracy across 678 unseen field photos, with reliability bars for each condition so you know when to double-check a result.
- Ask the agronomist — A built-in chat panel tailored to your scan, with quick buttons for organic treatment, chemical dosage, contagion risk, and irrigation/soil.
- Honest disclaimer — The app reminds users that results are AI estimates strictly for these 9 cotton leaf classes, and severe symptoms should be confirmed by a certified agronomist.

## Conditions It Recognizes

- Bacterial blight (Bacterial)
- Cotton leaf curl virus (Viral)
- Fusarium wilt (Fungal wilt)
- Verticillium wilt (Fungal wilt)
- Alternaria leaf spot (Fungal spot)
- Leaf reddening (Nutrient or stress)
- Jassid damage / hopperburn (Insect pest)
- Herbicide injury (Chemical damage)
- Healthy leaf (No problem found)

## Tech Stack

- ML & Data — Python, PyTorch, NumPy, Pandas, Scikit-learn, OpenCV
- Inference — ONNX, ONNX Runtime
- Web & Hosting — JavaScript/TypeScript, HTML, CSS, Vercel
- Docs & Plots — Markdown/LaTeX (IEEE format, 28 references), Matplotlib, Seaborn

## How I Built It

1. Data prep — Sorted the leaf photos into the 9 classes with stratified train/val/test splits. Added flips, rotations, normalization, and lighting-aware augmentations so real-world shadows and glare wouldn't throw the model off.
2. Models — Used Swin Transformer to push benchmark accuracy, then trained MobileNetV3-Small as the compact model meant for actual deployment.
3. Two-stage training — Started with a head warm-up (backbone frozen), then unfroze the upper layers for fine-tuning at a lower learning rate, saving checkpoints on validation performance.

```bash
python src/train.py --model swin --epochs 30 --batch-size 32 --lr 1e-4 --output runs/swin_best.pt
```

4. Evaluation & report — Logged loss/accuracy curves, confusion matrices, per-class metrics, and the 678-photo field test. Put together the report and plots for CSET344 (Image and Video Processing) at Bennett University.
5. ONNX export — Converted MobileNetV3-Small to ONNX and double-checked that its predictions matched PyTorch before deploying.

```bash
python src/export_onnx.py --checkpoint runs/mobilenetv3_small_best.pt --output models/mobilenetv3_small.onnx
python src/eval_onnx.py --onnx models/mobilenetv3_small.onnx --data data/val_manifest.csv
```

6. Frontend & deploy — Built the Scan, Ask the agronomist, and Conditions sections, tested everything locally, and pushed to GitHub so Vercel could handle the live build.

```bash
cd web
npm install
npm run dev
```

## Folder Structure

```text
PLANT_DETECT_AID/
├── docs/
├── models/
├── src/
├── web/
└── requirements.txt
```

## Run It Locally

```bash
git clone [https://github.com/Divyansh-Dwivedi-33/PLANT_DETECT_AID.git](https://github.com/Divyansh-Dwivedi-33/PLANT_DETECT_AID.git)
cd PLANT_DETECT_AID
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/infer_onnx.py --model models/mobilenetv3_small.onnx --image path/to/leaf.jpg
```

## A Few Limitations

- Blurry photos, heavy glare, or covered leaves will usually drop confidence.
- It only knows the 9 cotton leaf classes listed above—other crops will give unreliable results.

## Live App

https://plantx-dun.vercel.app/
