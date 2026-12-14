<div align="center">
  <img src="app/dukan_scan_logo/DukanScanLogo.png" alt="DukanScan Logo" width="140" />
  <h1>🛒 DukanScan — Automated Sudanese Retail Product Recognition & POS System</h1>
</div>

**DukanScan** is the first AI-powered Point-of-Sale (POS) and automated checkout system tailored specifically for Sudanese retail stores (*Dukans*) and supermarkets. Built using a custom-trained **YOLO26s** computer vision model and a **Streamlit** web interface, DukanScan detects products in real time via camera, matches them against an Excel pricing database, and generates instant, editable customer invoices.

---

## 🌟 Project Vision & Roadmap

Traditional checkout in local grocery stores relies heavily on manual price lookup and barcode scanning, which slows down queues during peak hours. **DukanScan** brings automated visual checkout to Sudanese retail:

* **Current Release (`v1.0` — 10 Core Products):** Trained and validated on 10 everyday Sudanese grocery items as an end-to-end proof of concept supporting real-time detection, live price overlays, and manual invoice editing.
* **Next Milestone (`v2.0` — 100+ Products):** Expanding the custom dataset, multi-angle augmentation, and YOLO model weights to recognize **100+ popular Sudanese FMCG products**, beverages, dairy, canned goods, and household essentials.

---

## 📦 Supported Products (`v1.0` — Initial 10 Classes)

The initial release recognizes the following 10 Sudanese retail products mapped directly to `prices.xlsx` and the YOLO model class indices:

| Class ID | Class Label (`data.yaml`) | Product Name | Category |
| :---: | :--- | :--- | :--- |
| `0` | `Alfarasha tomato paste` | **Alfarasha Tomato Paste** | Cooking Essentials |
| `1` | `Alghazaltain tea` | **Alghazaltain Tea** | Hot Beverages |
| `2` | `Bushra soap` | **Bushra Soap** | Personal Care & Hygiene |
| `3` | `Capo milk` | **Capo Milk** | Dairy |
| `4` | `Captin majid biscuits` | **Captin Majid Biscuits** | Snacks & Biscuits |
| `5` | `Kamra` | **Kamra** | Pantry & Staples |
| `6` | `Loli beef franks` | **Loli Beef Franks** | Canned & Processed Meats |
| `7` | `Nobo noodles` | **Nobo Noodles** | Instant Food |
| `8` | `Stim soda` | **Stim Soda** | Soft Drinks |
| `9` | `Tornado energy drink` | **Tornado Energy Drink** | Energy Drinks |

---

## ✨ Key Features

* **Real-Time Object Detection:** Powered by **YOLO26s** (supporting both `.onnx` for fast CPU inference and `.pt` PyTorch weights).
* **Live On-Screen Price Overlay:** Automatically sums detected items and renders the running total in bright green at the top-left corner of the camera feed.
* **Dynamic Excel Price Sync (`prices_counter.py`):** Matches detected class IDs with `prices.xlsx` so store owners can update prices without retraining the model.
* **Human-in-the-Loop Checkout & Edit Mode:**
  * **Check Out:** Instantly locks in the detected cart and generates a clean itemized receipt.
  * **Edit Mode:** Allows cashiers to adjust quantities or manually add/remove any of the 10 products before finalizing the invoice if an item is occluded or misclassified.
* **AWS-Inspired POS Interface:** Clean split-screen layout with live detection on the left and a compact, responsive billing panel on the right.

---

## 🗂️ Repository Structure

```text
SudaneseProductsRecognitionUsingYOLO/
├── app/
│   ├── app.py                     # Main Streamlit POS web application & UI
│   ├── prices_counter.py          # Excel price lookup, ID matching & invoice logic
│   ├── dukan_scan_logo/
│   │   └── DukanScanLogo.png      # DukanScan application logo
│   └── aws_logo/
│       └── AWS - LOGO 01 ICON (1).png
├── model/
│   ├── best(1).pt                 # Trained YOLO26s PyTorch weights
│   └── yolo26s_sudanese_product_recognition.onnx  # Exported ONNX model for fast inference
├── prices_data/
│   └── prices.xlsx                # Product ID, Name, and Unit Price catalog
└── README.md