# Fine-Tuned GPT vs Deep Neural Network

## Price Prediction from Amazon Product Descriptions

This project benchmarks **two fundamentally different approaches** to
predicting product prices from unstructured text:

1.  **A fine-tuned Large Language Model (GPT)**
2.  **A traditional Deep Neural Network (DNN)** trained on hashed text
    features

The goal is to understand **when semantic pretraining beats raw model
capacity** on a noisy, real-world regression task.

------------------------------------------------------------------------

## 📦 Dataset

-   **Source:** Hugging Face\
-   **Dataset:** `ed-donner/items_lite`\
-   **Description:** Amazon product items containing textual
    descriptions and prices

Each item includes: - `summary` --- unstructured product description\
- `price` --- ground-truth numeric value

------------------------------------------------------------------------

## 🧠 Models Compared

### 1️⃣ Fine-Tuned GPT (LLM)

-   **Base model:** `gpt-4o-mini`
-   **Training:** supervised fine-tuning (chat format)
-   **Input:** product description
-   **Output:** price (USD)
-   **Strength:** strong semantic priors learned from large-scale
    pretraining

### 2️⃣ Deep Neural Network (Traditional ML)

-   **Size:** \~289M parameters
-   **Architecture:** deep residual MLP
-   **Input features:** `HashingVectorizer` (binary bag-of-words)
-   **Feature size:** 5,000
-   **Target:** `log(price + 1)` (normalized)
-   **Loss:** Mean Absolute Error (L1)

------------------------------------------------------------------------

## ⚙️ Experiment Setup

-   **Evaluation:** identical held-out test set\

-   **Test size:** 500 items\

-   **Evaluation settings:**

    ``` bash
    --test_size 500 --eval_size 500 --workers 1
    ```

### Training splits

  Model                    Train   Validation   Test
  --------------------- -------- ------------ ------
  Fine-Tuned GPT           1,000          200    500
  Deep Neural Network     10,000        1,000    500

> **Note**\
> The NN was intentionally trained on more data because it is
> inexpensive to train.\
> GPT fine-tuning was kept smaller to control cost.\
> Despite this, the fine-tuned LLM outperformed the NN on the same test
> set.

Configuration details are stored in\
`results/compare/compare_summary.json`.

------------------------------------------------------------------------

## 📊 Results (Test Set)

  Model                                 MAE (Error)          R²
  ----------------------------------- ------------- -----------
  **Fine-Tuned GPT**                    **\$71.61**   **28.7%**
  Deep Neural Network (289M params)        \$101.80        8.4%

### Key Observations

-   The LLM explains **over 3× more variance** than the NN.
-   The NN strongly regresses toward the mean and underpredicts
    expensive items.
-   The LLM benefits from large-scale semantic pretraining and
    real-world pricing priors.

------------------------------------------------------------------------

## 🔍 Why the LLM Wins

Even with hundreds of millions of parameters, the NN is fundamentally
limited by its inputs:

-   Hashed bag-of-words features lose:
    -   token frequency
    -   numeric quantities
    -   semantic relationships
    -   brand and category meaning

The LLM implicitly understands: - product categories - brand value -
market price ranges - linguistic cues correlated with cost

This experiment shows that **pretraining and semantics matter more than
raw parameter count** for real-world NLP regression tasks.

------------------------------------------------------------------------

## ▶️ How to Run

### Environment setup (using `uv`)

``` bash
uv venv
uv add openai python-dotenv datasets huggingface_hub pydantic numpy scikit-learn tqdm plotly torch
```

Create a `.env` file (do not commit it):

``` env
OPENAI_API_KEY=your_key_here
HF_TOKEN=your_hf_token_here
```

------------------------------------------------------------------------

### Fine-Tuned GPT

**Evaluate using existing fine-tuned model**

``` bash
uv run python experiments/gpt_finetune_eval.py   --reuse_saved_model   --test_size 500   --eval_size 500   --workers 1
```

**(Optional) Fine-tune again**

``` bash
uv run python experiments/gpt_finetune_eval.py   --train_size 1000   --val_size 200   --test_size 500   --epochs 2   --workers 1
```

------------------------------------------------------------------------

### Deep Neural Network

**Train + evaluate**

``` bash
uv run python experiments/nn_train_eval.py   --train_size 10000   --val_size 1000   --test_size 500   --eval_size 500   --epochs 5   --workers 1
```

**Evaluate only (reuse saved model)**

``` bash
uv run python experiments/nn_train_eval.py   --reuse_saved   --test_size 500   --eval_size 500   --workers 1
```

------------------------------------------------------------------------

## 📁 Project Structure

    experiments/
      ├── gpt_finetune_eval.py
      ├── nn_train_eval.py
      └── compare_results.py

    src/price_predictor/
      ├── items.py
      └── evaluator.py

    results/
      ├── llm/
      ├── nn/
      └── compare/

------------------------------------------------------------------------

## 🔐 Notes on Reproducibility & Security

-   The fine-tuned model ID is included for reproducibility.
-   Running inference requires an OpenAI API key with access to the
    original project.
-   No API keys, secrets, or proprietary data are included in this
    repository.

------------------------------------------------------------------------

## 🚀 Future Work

-   Add TF-IDF or n-gram features to the NN
-   Include structured features (category, brand)
-   Predict price buckets instead of raw values
-   Compare against lightweight transformer encoders
-   Evaluate cost--accuracy trade-offs

------------------------------------------------------------------------

## 🧾 License

MIT License
