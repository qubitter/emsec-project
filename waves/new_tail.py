interp = Interpreter(MODEL, num_threads=os.cpu_count())   # default is 1 thread
encode = interp.get_signature_runner('encode')
decode = interp.get_signature_runner('decode')
tokenizer = Tokenizer.from_pretrained('UsefulSensors/moonshine-tiny')

WINDOW = 80000                        # model input: 5 s of raw 16 kHz audio, zero-padded
MAX_TOKENS = 64
MASK = np.triu(np.full((MAX_TOKENS, MAX_TOKENS), -np.inf, np.float32), 1)[None, None]
START, EOS = 1, 2

def transcribe(audio16k, max_new_tokens=MAX_TOKENS):
    buf = np.zeros((1, WINDOW), np.float32)
    audio16k = audio16k[-WINDOW:]                     # keep the newest 5 s
    buf[0, :len(audio16k)] = audio16k
    enc = encode(args_0=buf)['output_0']
    tokens = [START]
    while len(tokens) < min(MAX_TOKENS, 1 + max_new_tokens):
        t = np.zeros((1, MAX_TOKENS), np.int32)
        t[0, :len(tokens)] = tokens
        logits = decode(args_0=enc, args_1=t, args_2=MASK)['output_0']
        nxt = int(np.argmax(logits[0, len(tokens) - 1]))
        if nxt == EOS:
            break
        tokens.append(nxt)
    return tokenizer.decode(tokens[1:]).strip()
