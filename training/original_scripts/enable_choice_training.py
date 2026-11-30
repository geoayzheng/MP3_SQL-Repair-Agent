from pathlib import Path
p=Path(__file__).with_name('fit_adapter.py');s=p.read_text()
s=s.replace("parser.add_argument('--augmentation',type=Path);", "parser.add_argument('--choice-data',type=Path);parser.add_argument('--choice-max',type=int,default=200);parser.add_argument('--augmentation',type=Path);")
s=s.replace("    for chat,sql in pairs:", """    if args.choice_data:
        extra=[json.loads(l) for l in args.choice_data.read_text(encoding='utf8').splitlines()]
        assert all(r['source_split']=='train' for r in extra)
        random.Random(41).shuffle(extra)
        pairs.extend((r['chat'],r['target']) for r in extra[:args.choice_max])
    for chat,sql in pairs:""")
s=s.replace("'augmentation_sha256':", "'choice_sha256':hashlib.sha256(args.choice_data.read_bytes()).hexdigest() if args.choice_data else None,'augmentation_sha256':")
p.write_text(s,encoding='utf8')
