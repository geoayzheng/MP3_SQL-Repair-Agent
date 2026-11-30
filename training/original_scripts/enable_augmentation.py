from pathlib import Path
p=Path(__file__).with_name('fit_adapter.py')
s=p.read_text()
s=s.replace("parser.add_argument('--epochs'", "parser.add_argument('--augmentation',type=Path);parser.add_argument('--augmentation-max',type=int,default=240);parser.add_argument('--resume-adapter',type=Path)\n    parser.add_argument('--epochs'")
s=s.replace('model=get_peft_model(original,conf).cuda()',"""if args.resume_adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(original,str(args.resume_adapter),is_trainable=True,local_files_only=True,use_safetensors=True).cuda()
    else:
        model=get_peft_model(original,conf).cuda()""")
s=s.replace('    for chat,sql in examples():','''    pairs=list(examples())
    if args.augmentation:
        extra=[json.loads(l) for l in args.augmentation.read_text(encoding='utf8').splitlines()]
        assert all(r['source_split']=='train' for r in extra)
        random.Random(31).shuffle(extra)
        pairs.extend((r['chat'],r['gold_sql']) for r in extra[:args.augmentation_max])
    for chat,sql in pairs:''')
s=s.replace("'training_sha256':", "'augmentation_sha256':hashlib.sha256(args.augmentation.read_bytes()).hexdigest() if args.augmentation else None,'training_sha256':")
p.write_text(s,encoding='utf8')

