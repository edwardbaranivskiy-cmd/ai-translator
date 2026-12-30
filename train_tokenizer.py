from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.decoders import BPEDecoder

pairs = [
    ("Hello, how are you?", "Привіт, як твої справи?"),
    ("Good morning!", "Доброго ранку!"),
    ("Good evening!", "Доброго вечора!"),
    ("Thank you very much.", "Дуже тобі дякую."),
    ("You are welcome.", "Будь ласка."),
    ("Where is the train station?", "Де знаходиться залізничний вокзал?"),
    ("How much does this cost?", "Скільки це коштує?"),
    ("I need help.", "Мені потрібна допомога."),
    ("I do not understand.", "Я не розумію."),
    ("Can you speak slowly?", "Чи можете ви говорити повільніше?"),
    ("What is your name?", "Як тебе звати?"),
    ("My name is Alex.", "Мене звати Алекс."),
    ("I am from Ukraine.", "Я з України."),
    ("I love programming.", "Я люблю програмування."),
    ("This app works offline.", "Цей додаток працює без інтернету."),
    ("Have a nice day!", "Гарного дня!"),
    ("See you later.", "Побачимося пізніше."),
    ("Excuse me, where is the exit?", "Вибачте, де тут вихід?"),
    ("I want to drink water.", "Я хочу випити води."),
    ("Everything will be fine.", "Все буде добре.")
]

all_texts = [en for en, ua in pairs] + [ua for en, ua in pairs]

tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()

trainer = BpeTrainer(
    vocab_size=500,
    special_tokens=["[PAD]", "[UNK]", "[SOS]", "[EOS]"]
)

tokenizer.train_from_iterator(all_texts, trainer=trainer)
tokenizer.save("bilingual_tokenizer.json")

print(f"Двомовний словник готовий! Розмір: {tokenizer.get_vocab_size()} токенів.")
