import pandas as pd
import numpy as np
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from transformers import AutoTokenizer, TFDistilBertForSequenceClassification
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.losses import SparseCategoricalCrossentropy

# IMPORTS
from Preprocessing import augment_dataset
import OneTimeSetup
import BackTranslator

# PATHS
TRAIN_FIXED = 'Dataset/train_fixed.csv'
TEST_FIXED = 'Dataset/test_fixed.csv'
BACK_TRANS_PATH = 'Dataset/train_back_translated.csv'
AUG_FILE = 'new_dataset/train_aug_transformer.csv' 

# SETUP
os.makedirs('SavedModels', exist_ok=True)
os.makedirs('ModelPredicts', exist_ok=True)
os.makedirs('new_dataset', exist_ok=True)

# HYPERPARAMETERS
# We use DistilBERT (lighter, faster version of BERT)
MODEL_NAME = 'distilbert-base-uncased' 
MAX_LEN = 160           # Reduced from 300 to save memory (BERT is heavy)
BATCH_SIZE = 16         
EPOCHS = 10             # Transformers learn very fast
TEST_SIZE = 0.2
LEARNING_RATE = 2e-5    # Crucial: Very small learning rate for Fine-Tuning

def check_and_prepare_data():
    if not os.path.exists(TRAIN_FIXED) or not os.path.exists(TEST_FIXED):
        print("Cleaned data not found. Running OneTimeSetup...")
        OneTimeSetup.run_cleanup()
    
    if not os.path.exists(BACK_TRANS_PATH):
        print("Back-Translated data not found. Using available data only.")

def get_bert_inputs(tokenizer, texts, max_len):
    # Convert text into BERT-readable tokens
    inputs = tokenizer(
        text=list(texts),
        add_special_tokens=True,
        max_length=max_len,
        truncation=True,
        padding='max_length',
        return_tensors='tf',
        return_token_type_ids=False,
        return_attention_mask=True,
        verbose=True
    )
    return dict(inputs)

if __name__ == "__main__":
    print("PIPELINE: TRANSFORMER (DISTILBERT)")
    
    # 1. CHECK PIPELINE
    check_and_prepare_data()

    # 2. LOAD DATA
    print("Loading Data...")
    df_full = pd.read_csv(TRAIN_FIXED)
    df_full['clean_text'] = df_full['clean_text'].fillna("").astype(str)

    # 3. SPLIT (Anti-Leakage)
    print("Splitting Train/Validation...")
    le = LabelEncoder()
    df_full['label_id'] = le.fit_transform(df_full['review'])
    classes = le.classes_
    
    indices_train, indices_val = train_test_split(
        df_full.index, 
        test_size=TEST_SIZE, 
        random_state=42, 
        stratify=df_full['label_id']
    )
    
    X_train_raw = df_full.loc[indices_train, 'clean_text']
    y_train_raw = df_full.loc[indices_train, 'review']
    X_val_raw = df_full.loc[indices_val, 'clean_text']
    y_val_numeric = df_full.loc[indices_val, 'label_id'].values

    # 4. MERGE BACK-TRANSLATION
    if os.path.exists(BACK_TRANS_PATH):
        print("Merging Back-Translation...")
        df_back = pd.read_csv(BACK_TRANS_PATH)
        train_ids = df_full.loc[indices_train, 'id'].values
        df_back_safe = df_back[df_back['id'].isin(train_ids)].copy()
        
        if not df_back_safe.empty:
            df_back_safe['text'] = df_back_safe['text'].astype(str)
            X_train_raw = pd.concat([X_train_raw, df_back_safe['text']])
            y_train_raw = pd.concat([y_train_raw, df_back_safe['review']])

    # 5. AUGMENTATION
    # We create a specific augmentation file for the transformer
    if os.path.exists(AUG_FILE):
        print(f"Loading Augmented Data: {AUG_FILE}")
        df_train_aug = pd.read_csv(AUG_FILE)
        df_train_aug['clean_text'] = df_train_aug['clean_text'].fillna("").astype(str)
    else:
        print("Generating Augmented Data...")
        df_train_split = pd.DataFrame({'clean_text': X_train_raw, 'review': y_train_raw})
        df_train_aug = augment_dataset(df_train_split, strategy='nltk')
        df_train_aug.to_csv(AUG_FILE, index=False)

    y_train_final = le.transform(df_train_aug['review'])

    # 6. BERT TOKENIZATION
    print(f"Loading Tokenizer ({MODEL_NAME})...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    print("Tokenizing Training Data...")
    train_inputs = get_bert_inputs(tokenizer, df_train_aug['clean_text'], MAX_LEN)
    
    print("Tokenizing Validation Data...")
    val_inputs = get_bert_inputs(tokenizer, X_val_raw, MAX_LEN)

    # 7. MODEL SETUP
    print(f"Downloading Model ({MODEL_NAME})...")
    model = TFDistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=len(classes),
        use_safetensors=False
    )

    # Transformers need a very specific optimizer configuration
    optimizer = Adam(learning_rate=LEARNING_RATE)
    # from_logits=True because BERT outputs raw scores, not probabilities
    loss = SparseCategoricalCrossentropy(from_logits=True)
    
    model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])

    # 8. TRAINING
    print("Starting Training...")
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True, verbose=1),
        ModelCheckpoint('SavedModels/transformer_best.keras', monitor='val_accuracy', save_best_only=True, verbose=1)
    ]

    # Note: We pass dictionary of inputs (input_ids, attention_mask)
    model.fit(
        train_inputs,
        y_train_final,
        validation_data=(val_inputs, y_val_numeric),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    # 9. EVALUATION
    print("Evaluating Transformer...")
    # Transformers output logits (raw scores)
    val_logits = model.predict(val_inputs).logits 
    val_preds = np.argmax(val_logits, axis=1)
    
    acc = accuracy_score(y_val_numeric, val_preds)
    print("\n" + "="*40)
    print(f"OFFLINE ACCURACY SCORE: {acc:.2%}")
    print("="*40 + "\n")
    
    print("CLASSIFICATION REPORT")
    print(classification_report(y_val_numeric, val_preds, target_names=[str(c) for c in classes], zero_division=0))
    print("CONFUSION MATRIX")
    print(confusion_matrix(y_val_numeric, val_preds))

    # 10. SUBMISSION
    print("Generating Submission...")
    df_test = pd.read_csv(TEST_FIXED)
    df_test['clean_text'] = df_test['clean_text'].fillna("").astype(str)
    
    test_inputs = get_bert_inputs(tokenizer, df_test['clean_text'], MAX_LEN)
    
    test_logits = model.predict(test_inputs).logits
    sub_preds = np.argmax(test_logits, axis=1)
    
    sub_file = "ModelPredicts/submission_transformer.csv"
    pd.DataFrame({
        'id': df_test['id'], 
        'review': le.inverse_transform(sub_preds)
    }).to_csv(sub_file, index=False)
    
    print(f"Saved: {sub_file}")
    print("Done!")