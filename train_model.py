import random
import torch
import torch.nn as nn
import torch.optim as optim
from tokenizers import Tokenizer
from tokenizers.decoders import BPEDecoder
from train_tokenizer import pairs

tokenizer = Tokenizer.from_file("bilingual_tokenizer.json")
VOCAB_SIZE = tokenizer.get_vocab_size()
PAD_ID = tokenizer.token_to_id("[PAD]")
SOS_ID = tokenizer.token_to_id("[SOS]")
EOS_ID = tokenizer.token_to_id("[EOS]")

class AttentionTranslator(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.encoder = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.decoder = nn.GRU(embed_dim + hidden_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, src, trg):
        enc_out, hidden = self.encoder(self.embedding(src))
        outputs = []
        for t in range(trg.size(1)):
            trg_emb = self.embedding(trg[:, t:t+1])
            h_expanded = hidden.transpose(0, 1).repeat(1, enc_out.size(1), 1)
            scores = self.attn(torch.cat((h_expanded, enc_out), dim=-1))
            weights = torch.softmax(scores, dim=1)
            context = torch.sum(weights * enc_out, dim=1, keepdim=True)
            dec_in = torch.cat((trg_emb, context), dim=-1)
            dec_out, hidden = self.decoder(dec_in, hidden)
            out = self.fc_out(torch.cat((dec_out, context), dim=-1))
            outputs.append(out)
        return torch.cat(outputs, dim=1)

model = AttentionTranslator(VOCAB_SIZE)
optimizer = optim.Adam(model.parameters(), lr=0.005)
criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

data = []
for en, ua in pairs:
    src_ids = tokenizer.encode(en).ids
    trg_ids = [SOS_ID] + tokenizer.encode(ua).ids + [EOS_ID]
    data.append((torch.tensor([src_ids]), torch.tensor([trg_ids])))

print("Навчаю модель з механізмом уваги (Attention)...")
for epoch in range(1, 201):
    random.shuffle(data)
    total_loss = 0
    for src, trg in data:
        optimizer.zero_grad()
        output = model(src, trg[:, :-1])
        loss = criterion(output.reshape(-1, VOCAB_SIZE), trg[:, 1:].reshape(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if epoch % 50 == 0:
        print(f"Епоха {epoch}/200 | Помилка (Loss): {total_loss/len(data):.4f}")

torch.save(model.state_dict(), "translator_model.pth")

def translate(sentence, max_len=25):
    model.eval()
    with torch.no_grad():
        src = torch.tensor([tokenizer.encode(sentence).ids])
        enc_out, hidden = model.encoder(model.embedding(src))
        trg_ids = [SOS_ID]
        for _ in range(max_len):
            trg_emb = model.embedding(torch.tensor([[trg_ids[-1]]]))
            h_expanded = hidden.transpose(0, 1).repeat(1, enc_out.size(1), 1)
            scores = self.attn(torch.cat((h_expanded, enc_out), dim=-1)) if False else model.attn(torch.cat((h_expanded, enc_out), dim=-1))
            weights = torch.softmax(scores, dim=1)
            context = torch.sum(weights * enc_out, dim=1, keepdim=True)
            dec_in = torch.cat((trg_emb, context), dim=-1)
            dec_out, hidden = model.decoder(dec_in, hidden)
            out = model.fc_out(torch.cat((dec_out, context), dim=-1))
            next_token = out.argmax(dim=-1).item()
            if next_token == EOS_ID:
                break
            trg_ids.append(next_token)
    # Акуратно збираємо слова, відновлюючи пробіли між токенами
    tokens = [tokenizer.id_to_token(i) for i in trg_ids[1:]]
    text = " ".join(tokens)
    for punct in [" ,", " .", " !", " ?"]:
        text = text.replace(punct, punct.strip())
    return text

print("\n--- Тест живого перекладу (з Attention) ---")
for test_en in ["Hello, how are you?", "I love programming.", "This app works offline.", "Where is the train station?"]:
    print(f"EN: {test_en}\nUA: {translate(test_en)}\n")
