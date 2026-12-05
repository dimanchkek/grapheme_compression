# Добавить файл в .gitignore
grapheme-compression/
├── README.md                    # Описание, как запускать, таблица моделей
├── requirements.txt             # numpy, torch, transformers, sentencepiece, scipy
├── data/
│   ├── taiga_corpus/            # 5 жанров (news, fiction, conversation, social, pop_sci)
│   └── skeleton_spm.model       # Токенизатор скелетов (SentencePiece)
├── codec/
│   ├── skeletonize.py           # Удаление гласных (политика L1)
│   └── metrics.py               # CER, WER, chrF, разложение ошибок
├── models/
│   ├── train_lora.py            # LoRA-обучение T5-base (r=32, alpha=64)
│   ├── train_full.py            # Full fine-tuning T5-base и T5-large
│   └── baselines.py             # echo, n-gram, dictionary, BERT
├── eval/
│   ├── evaluate.py              # Прогон всех моделей на тестовом сплите
│   └── results/                 # JSONL с гипотезами и метриками (eval_models.jsonl)
├── notebooks/
│   └── analysis.ipynb           # Статистика (Wilcoxon), графики, качественный разбор
└── scripts/
    └── reproduce.sh             # One-liner для полного воспроизведения