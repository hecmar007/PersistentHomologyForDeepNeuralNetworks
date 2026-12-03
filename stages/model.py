"""Load and split the dataset, construct BERT, then train or load the classifier."""

def load_imdb(path):
    raw = pd.read_csv(path)
    return pd.DataFrame({'text': raw['review'],
                         'label': raw['sentiment'].map({'negative': 0, 'positive': 1})})


def load_ag_news(folder):
    def read(path):
        # Works with the Kaggle layout (header "Class Index,Title,Description")
        # and with the original Zhang et al. files (same 3 columns, no header).
        raw = pd.read_csv(path)
        if not {'Class Index', 'Title', 'Description'}.issubset(raw.columns):
            raw = pd.read_csv(path, header=None, names=['Class Index', 'Title', 'Description'])
        return raw
    raw = pd.concat([read(f'{folder}/train.csv'), read(f'{folder}/test.csv')], ignore_index=True)
    return pd.DataFrame({'text': raw['Title'].astype(str) + '. ' + raw['Description'].astype(str),
                         'label': raw['Class Index'].astype(int) - 1})     # 1-indexed → 0-indexed


df = load_imdb(IMDB_CSV) if DATASET == 'imdb' else load_ag_news(AG_NEWS_DIR)

max_samples = DATASET_INFO[DATASET]['max_samples']
if max_samples is not None and len(df) > max_samples:
    df = df.sample(n=max_samples, random_state=SPLIT_SEED).reset_index(drop=True)
    print(f"Sub-sampled to {len(df)} rows (max_samples = {max_samples})")

train_df, test_df = train_test_split(df, test_size=0.2, random_state=SPLIT_SEED, stratify=df['label'])
train_df, val_df  = train_test_split(train_df, test_size=0.1, random_state=SPLIT_SEED,
                                     stratify=train_df['label'])


class TextDataset(Dataset):
    """Returns raw (text, label) pairs; tokenisation happens per batch in `collate_fn` (section 3)."""
    def __init__(self, frame):
        self.texts  = frame['text'].tolist()
        self.labels = frame['label'].astype(int).tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]


train_dataset, val_dataset, test_dataset = map(TextDataset, (train_df, val_df, test_df))

print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")
display(df.head())


class BertClassifierWithActivations(nn.Module):
    def __init__(self, model_path, num_labels, dropout=0.1):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_path, local_files_only=True,
                                              output_hidden_states=True)
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        # hidden_states: tuple of L+1 tensors (batch, seq_len, hidden):
        #   [0] embedding output, [1..L] output of each encoder layer
        hidden_states = self.bert(input_ids=input_ids, attention_mask=attention_mask).hidden_states
        logits = self.classifier(self.dropout(hidden_states[-1][:, 0, :]))   # final-layer [CLS]
        return {'logits': logits, 'hidden_states': hidden_states}


tokenizer = BertTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)

def collate_fn(batch):
    """Tokenise a batch, padding only to the longest text in it (much faster than padding to MAX_LENGTH;
    padded positions are masked, so the outputs are the same)."""
    texts, labels = zip(*batch)
    enc = tokenizer(list(texts), max_length=MAX_LENGTH, truncation=True, padding=True,
                    return_tensors='pt')
    return {'input_ids': enc['input_ids'], 'attention_mask': enc['attention_mask'],
            'label': torch.tensor(labels, dtype=torch.long)}


torch.manual_seed(SPLIT_SEED)
model  = BertClassifierWithActivations(MODEL_PATH, NUM_LABELS).to(device)
LAYERS = model.bert.config.num_hidden_layers
print(f"Model: {LAYERS} encoder layers, hidden size {model.bert.config.hidden_size}, "
      f"{NUM_LABELS} output classes, on {device}")


def run_epoch(loader, optimizer=None, scheduler=None):
    """One pass over `loader`; trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CrossEntropyLoss()
    total_loss, correct = 0.0, 0
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader, start=1):
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels         = batch['label'].to(device)
            logits = model(input_ids, attention_mask)['logits']
            loss   = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
            total_loss += loss.item()
            correct    += (logits.argmax(dim=1) == labels).sum().item()
            if training and step % 100 == 0:
                print(f'Batch {step}/{len(loader)} | mean training loss {total_loss / step:.4f}')
    return total_loss / len(loader), correct / len(loader.dataset)


if TRAIN_MODEL:
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, collate_fn=collate_fn)
    optimizer    = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps  = len(train_loader) * EPOCHS
    scheduler    = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=total_steps // 10,
                                                   num_training_steps=total_steps)
    for epoch in range(EPOCHS):
        tr_loss, tr_acc = run_epoch(train_loader, optimizer, scheduler)
        vl_loss, vl_acc = run_epoch(val_loader)
        print(f"Epoch {epoch + 1}/{EPOCHS} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {vl_loss:.3f} acc {vl_acc:.3f}")
    if SAVE_CHECKPOINT:
        torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'val_acc': vl_acc, 'val_loss': vl_loss}, CHECKPOINT_PATH)
        print(f"Saved checkpoint to '{CHECKPOINT_PATH}'")
else:
    try:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    except FileNotFoundError:
        raise FileNotFoundError(f"No checkpoint at '{CHECKPOINT_PATH}'. "
                                "Run bash submit-grid.sh --train to fine-tune first.") from None
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded '{CHECKPOINT_PATH}' (epoch {checkpoint.get('epoch', '?')}, "
          f"val_acc = {checkpoint.get('val_acc', float('nan')):.3f})")
model.eval();
