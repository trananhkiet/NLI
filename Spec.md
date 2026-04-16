# Assignment 2 – CS2308.CH201

This is Assignment 2 of class CS2308.CH201.

Participants are required to design (or reuse) a neural network architecture to solve a Natural Language Inference (NLI) problem. Then, train the model on English NLI datasets based on the designed architecture.

The training data is not restricted, but must include labels following this convention:
- `0` → entailment  
- `1` → neutral  
- `2` → contradiction  

Some datasets that can be used include:
- SNLI  
- MNLI  
- SciTail  

(See the Data page for more details.)

---

## I. Model Training

The model will be trained on the user's side with the following constraints:

1. The number of parameters must not exceed **40 million**.  
2. Use **PyTorch** and **Hugging Face Transformers** to ensure compatibility with the grading system on **CodaBench**.  
3. Compatible with the following libraries:
   - Scikit-Learn (1.7.2)
   - SciPy (1.15.3)
   - PyTorch (2.5.1)
   - Transformers (4.57.3)

---

## II. Tokenizer and Model Architecture

Build a tokenizer to split English sentences into tokens suitable for the model and train an NLI model based on the provided files in `NLI-Starting-Kit.zip`.

### File descriptions:

### 1. `train.py`
- Build a tokenizer and save it in the `MODEL` directory.
- Use the defined NLI architecture to train the model on English data.
- The best model is saved in the `MODEL` directory (along with the tokenizer).
- Uses the MNLI dataset by default.
- Participants may combine multiple datasets for training.
- This file is only a guideline and does not need to be followed exactly.

---

### 2. `test.py`
- Loads the trained model for testing.
- Can be used to verify results before submitting to CodaBench.
- If this file fails, the grading system will also fail.
- You may change the test dataset, but should NOT modify other parts.

---

### 3. `model.py`

Defines the model architecture and input processing.

Includes:
- Classes: `NLIConfig`, `NLI`
- Functions: `collate_fn`, `tokenizes`

#### `collate_fn`
- Input: batch of samples (token ID lists + labels)
- Output: formatted data matching the `forward()` method of `NLI`

#### `tokenizes`
- Uses tokenizer to convert text into token sequences
- Must enforce max sequence length if the model has input limits

#### `NLIConfig` class
- Must inherit from `PreTrainedConfig`
- Stores:
  - `vocab_size`: tokenizer size
  - `hidden_size`: embedding dimension
  - `nclass`: number of labels
- Can be customized

#### `NLI` class
- Must inherit from `PreTrainedModel`
- Defines architecture and computation

Must override:

##### `__init__()`
- Define model layers
- Example includes:
  - Embedding layer
  - LSTM layer
  - Linear layer
- Can modify architecture (≤ 40M parameters)

##### `forward()`
- Computes:
  - logits
  - loss
- Must match inputs prepared in `collate_fn`

---

## III. Submission

1. Submit a ZIP file containing:
   - `model.py`
   - `MODEL/` (trained model + tokenizer)

   ❌ Do NOT include:
   - `train.py`
   - `test.py`

2. Requirements:
   - Must have a score in the **[Results]** tab
   - Submit the best `model.py` to the university Moodle
   - The **[Results]** score will be used for grading

⚠️ Note:
- Do NOT upload the `MODEL` folder to Moodle
- It is unnecessary and may exceed storage limits