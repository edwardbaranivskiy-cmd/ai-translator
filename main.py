import torch
import torch.nn as nn
from tokenizers import Tokenizer
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.textinput import TextInput
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.core.window import Window

# Темна тема додатку
Window.clearcolor = (0.11, 0.12, 0.15, 1)

# 1. Завантаження словника та моделі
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

model = AttentionTranslator(VOCAB_SIZE)
model.load_state_dict(torch.load("translator_model.pth", map_location="cpu"))
model.eval()

def translate_text(sentence, max_len=25):
    sentence = sentence.strip()
    if not sentence:
        return "Введіть текст англійською..."
    with torch.no_grad():
        src = torch.tensor([tokenizer.encode(sentence).ids])
        enc_out, hidden = model.encoder(model.embedding(src))
        trg_ids = [SOS_ID]
        for _ in range(max_len):
            trg_emb = model.embedding(torch.tensor([[trg_ids[-1]]]))
            h_expanded = hidden.transpose(0, 1).repeat(1, enc_out.size(1), 1)
            scores = model.attn(torch.cat((h_expanded, enc_out), dim=-1))
            weights = torch.softmax(scores, dim=1)
            context = torch.sum(weights * enc_out, dim=1, keepdim=True)
            dec_in = torch.cat((trg_emb, context), dim=-1)
            dec_out, hidden = model.decoder(dec_in, hidden)
            out = model.fc_out(torch.cat((dec_out, context), dim=-1))
            next_token = out.argmax(dim=-1).item()
            if next_token == EOS_ID:
                break
            trg_ids.append(next_token)
    tokens = [tokenizer.id_to_token(i) for i in trg_ids[1:]]
    text = " ".join(tokens)
    for punct in [" ,", " .", " !", " ?"]:
        text = text.replace(punct, punct.strip())
    return text

# 2. Графічний інтерфейс додатку
class TranslatorApp(App):
    def build(self):
        layout = BoxLayout(orientation='vertical', padding=30, spacing=20)

        title = Label(
            text="AI Перекладач (Offline)",
            font_size='24sp',
            bold=True,
            size_hint_y=None,
            height=60,
            color=(0.3, 0.8, 1, 1)
        )

        self.input_box = TextInput(
            hint_text="Введіть фразу англійською (напр. I love programming.)",
            font_size='18sp',
            size_hint_y=0.35,
            background_color=(0.18, 0.2, 0.25, 1),
            foreground_color=(1, 1, 1, 1),
            padding=[15, 15]
        )

        translate_btn = Button(
            text="ПЕРЕКЛАСТИ",
            font_size='20sp',
            bold=True,
            size_hint_y=None,
            height=90,
            background_color=(0.2, 0.6, 0.9, 1)
        )
        translate_btn.bind(on_press=self.on_translate)

        self.output_label = Label(
            text="Тут з'явиться український переклад",
            font_size='20sp',
            size_hint_y=0.45,
            halign='center',
            valign='middle',
            color=(0.9, 0.95, 1, 1)
        )
        self.output_label.bind(size=self.output_label.setter('text_size'))

        layout.add_widget(title)
        layout.add_widget(self.input_box)
        layout.add_widget(translate_btn)
        layout.add_widget(self.output_label)
        return layout

    def on_translate(self, instance):
        result = translate_text(self.input_box.text)
        self.output_label.text = result

if __name__ == "__main__":
    TranslatorApp().run()
