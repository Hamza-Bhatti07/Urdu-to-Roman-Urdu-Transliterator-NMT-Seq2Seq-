import streamlit as st
import torch
import torch.nn as nn
import torch.nn.utils.rnn as rnn_utils
import re
import json
import os
from collections import defaultdict
from huggingface_hub import hf_hub_download

# --- CONFIGURATION ---
HF_REPO_ID = "Hamza-Bhatti07/Urdu2Roman_Urdu_transliterator" 
MODEL_FILENAME = "Urdu_Transliterator.pt"
TOKENIZER_FILENAME = "bpe_tokenizer.json" 

# Set page config
st.set_page_config(page_title="Urdu to Roman Urdu Transliterator", layout="centered")

# Define device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize session state for text input
if 'urdu_text' not in st.session_state:
    st.session_state.urdu_text = ""

# --- MODEL CLASSES (Must match training code exactly) ---

class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers=2, dropout=0.1, PAD_ID=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=PAD_ID)
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(
            embed_size, hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout, bidirectional=True
        )
        self.h_projection = nn.Linear(2 * hidden_size, hidden_size)
        self.c_projection = nn.Linear(2 * hidden_size, hidden_size)

    def forward(self, src, src_len):
        emb = self.embedding(src)
        packed = rnn_utils.pack_padded_sequence(emb, src_len.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, (h, c) = self.lstm(packed)
        out, _ = rnn_utils.pad_packed_sequence(packed_out, batch_first=True)

        h_forward = h[-2, :, :]
        h_backward = h[-1, :, :]
        h_combined = torch.cat((h_forward, h_backward), dim=1)
        h_projected = self.h_projection(h_combined)

        c_forward = c[-2, :, :]
        c_backward = c[-1, :, :]
        c_combined = torch.cat((c_forward, c_backward), dim=1)
        c_projected = self.c_projection(c_combined)

        return out, (h_projected, c_projected)

class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers=4, dropout=0.1, PAD_ID=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=PAD_ID)
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc_out = nn.Linear(hidden_size, vocab_size)

    def forward(self, tgt, hidden):
        emb = self.embedding(tgt)
        out, hidden = self.lstm(emb, hidden)
        logits = self.fc_out(out)
        return logits, hidden

class BPETokenizer:
    def __init__(self, vocab_size=10000, special_tokens=None):
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens or ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
        self.vocab = {}
        self.merges = []
        self.word_freqs = {}
        self.token_to_id = {}
        self.id_to_token = {}
    
    def get_stats(self, vocab):
        pairs = defaultdict(int)
        for word, freq in vocab.items():
            symbols = word.split()
            for i in range(len(symbols)-1):
                pairs[symbols[i], symbols[i+1]] += freq
        return pairs
    
    def merge_vocab(self, pair, vocab):
        new_vocab = {}
        bigram = re.escape(' '.join(pair))
        p = re.compile(r'(?<!\S)' + bigram + r'(?=\S)')
        for word in vocab:
            new_word = p.sub(''.join(pair), word)
            new_vocab[new_word] = vocab[word]
        return new_vocab
    
    def encode(self, text):
        tokens = []
        for word in text.split():
            word = " ".join(list(word)) + " </w>"
            
            for merge in self.merges:
                bigram = re.escape(' '.join(merge))
                p = re.compile(r'(?<!\S)' + bigram + r'(?=\S)')
                word = p.sub(''.join(merge), word)
                
            subwords = word.split()
            for subword in subwords:
                if subword in self.token_to_id:
                    tokens.append(self.token_to_id[subword])
                else:
                    tokens.append(self.token_to_id["[UNK]"])
                    
        return tokens
    
    def decode(self, ids):
        text = ""
        for id in ids:
            if id in self.id_to_token:
                token = self.id_to_token[id]
                if token == "</w>":
                    text += " "
                elif token.startswith("##"):
                    text += token[2:]
                else:
                    text += token
        
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    @classmethod
    def load(cls, path):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        tokenizer = cls(data["vocab_size"], data["special_tokens"])
        tokenizer.merges = [tuple(merge) for merge in data["merges"]]
        tokenizer.token_to_id = {k: v for k, v in data["token_to_id"].items()}
        tokenizer.id_to_token = {int(k): v for k, v in data["id_to_token"].items()}
        return tokenizer

class Transliterator:
    def __init__(self, encoder, decoder, tokenizer, device, num_layers_dec):
        self.encoder = encoder
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.device = device
        self.num_layers_dec = num_layers_dec
        
    def normalize_urdu(self, text):
        text = re.sub(r"[ۂٰٖؔؕ]", "", text)
        text = re.sub(r"[۰-۹]", lambda x: str(ord(x.group())-1776), text)
        text = re.sub(r"\s+", " ", text).strip()
        return text
        
    def init_decoder_hidden(self, enc_h, enc_c):
        dec_h = enc_h.unsqueeze(0).repeat(self.num_layers_dec, 1, 1)
        dec_c = enc_c.unsqueeze(0).repeat(self.num_layers_dec, 1, 1)
        return dec_h, dec_c
        
    def transliterate(self, urdu_text, max_len=50):
        self.encoder.eval()
        self.decoder.eval()
        
        urdu_norm = self.normalize_urdu(urdu_text)
        tokens = [self.tokenizer.token_to_id["[CLS]"]] + self.tokenizer.encode(urdu_norm) + [self.tokenizer.token_to_id["[SEP]"]]
        src_tensor = torch.LongTensor(tokens).unsqueeze(0).to(self.device)
        src_len = torch.LongTensor([len(tokens)]).to(self.device)
        
        with torch.no_grad():
            enc_out, (enc_h, enc_c) = self.encoder(src_tensor, src_len)
            dec_h, dec_c = self.init_decoder_hidden(enc_h, enc_c)
            input_tok = torch.LongTensor([[self.tokenizer.token_to_id["[CLS]"]]]).to(self.device)
            result = []
            
            for t in range(max_len):
                dec_out, (dec_h, dec_c) = self.decoder(input_tok, (dec_h, dec_c))
                pred_token = dec_out.argmax(2).item()
                
                if pred_token == self.tokenizer.token_to_id["[SEP]"]:
                    break
                    
                result.append(pred_token)
                input_tok = torch.LongTensor([[pred_token]]).to(self.device)
                
            roman_text = self.tokenizer.decode(result)
            roman_text = re.sub(r'\s+', ' ', roman_text).strip()
            return roman_text

# --- LOADING FUNCTION ---

@st.cache_resource
def load_deployment_model():
    """
    Downloads model from Hugging Face and loads it into memory.
    """
    try:
        # 1. DOWNLOAD/LOCATE MODEL
        # This downloads the file to a local cache managed by HF
        st.info(f"Downloading model from Hugging Face: {HF_REPO_ID}...")
        model_path = hf_hub_download(repo_id=HF_REPO_ID, filename=MODEL_FILENAME)
        
        # 2. LOCATE TOKENIZER
        # We try to find the tokenizer locally first. 
        # If you didn't upload it to GitHub, we try to download it from HF.
        tokenizer_path = TOKENIZER_FILENAME
        
        # Check if tokenizer exists in root
        if not os.path.exists(tokenizer_path):
            # Check original data folder path
            if os.path.exists(f"data/processed/{TOKENIZER_FILENAME}"):
                tokenizer_path = f"data/processed/{TOKENIZER_FILENAME}"
            else:
                # Fallback: Try downloading tokenizer from HF as well
                st.info("Tokenizer not found locally, downloading from Hugging Face...")
                try:
                    tokenizer_path = hf_hub_download(repo_id=HF_REPO_ID, filename=TOKENIZER_FILENAME)
                except Exception:
                    st.error(f"Could not find {TOKENIZER_FILENAME} in local files or Hugging Face.")
                    return None

        # 3. LOAD TOKENIZER
        tokenizer = BPETokenizer.load(tokenizer_path)
        
        # 4. LOAD MODEL CHECKPOINT
        # weights_only=False is required because older PyTorch saves use pickle
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        
        # Get vocab size from checkpoint or tokenizer
        if 'vocab_size' in checkpoint:
            vocab_size = checkpoint['vocab_size']
        else:
            vocab_size = len(tokenizer.token_to_id)
        
        # Get special token IDs
        PAD_ID = tokenizer.token_to_id.get("[PAD]", 0)
        
        # Get config from checkpoint
        if 'config' in checkpoint:
            config = checkpoint['config']
        else:
            # Default fallback if config isn't in checkpoint
            config = {
                "embed_size": 256,
                "hidden_size": 512,
                "num_layers_enc": 2,
                "num_layers_dec": 4,
                "dropout": 0.1
            }
        
        # Initialize models
        encoder = Encoder(
            vocab_size,
            config["embed_size"],
            config["hidden_size"],
            num_layers=config["num_layers_enc"],
            dropout=config["dropout"],
            PAD_ID=PAD_ID
        )
        decoder = Decoder(
            vocab_size,
            config["embed_size"],
            config["hidden_size"],
            num_layers=config["num_layers_dec"],
            dropout=config["dropout"],
            PAD_ID=PAD_ID
        )
        
        # Load state dictionaries
        encoder.load_state_dict(checkpoint['encoder'])
        decoder.load_state_dict(checkpoint['decoder'])
        
        # Move to device
        encoder.to(device)
        decoder.to(device)
        
        # Create transliterator
        transliterator = Transliterator(encoder, decoder, tokenizer, device, config["num_layers_dec"])
        
        return transliterator

    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

# --- MAIN APP ---

def main():
    st.title("اردو سے رومن ٹرانسلٹریٹر")
    st.markdown("اردو متن درج کریں اور اس کا رومن انگریزی ترجمہ حاصل کریں")
    
    # Load model (Cached)
    with st.spinner("ماڈل لوڈ ہو رہا ہے... (پہلی بار وقت لگ سکتا ہے)"):
        transliterator = load_deployment_model()
    
    if transliterator is None:
        st.error("ماڈل لوڈ کرنے میں ناکام۔ کنکشن چیک کریں۔")
        return
    
    # Input text using session state
    urdu_text = st.text_area(
        "اردو متن درج کریں:", 
        value=st.session_state.urdu_text, 
        height=150, 
        placeholder="یہاں اردو متن لکھیں...",
        key="text_input"
    )
    
    # Update session state when text changes
    st.session_state.urdu_text = urdu_text
    
    # Example section
    st.markdown("### مثالیں آزمائیں:")
    
    examples = [
        "یہ ایک مثال ہے",
        "آپ کیسے ہیں؟",
        "میں اردو بولتا ہوں",
        "آج کا موسم کیسا ہے؟",
        "میرا نام علاء الدین ہے"
    ]
    
    cols = st.columns(len(examples))
    for i, example in enumerate(examples):
        if cols[i].button(example, key=f"example_{i}"):
            # Update session state and rerun
            st.session_state.urdu_text = example
            st.rerun()
    
    # Transliterate button
    if st.button("ٹرانسلٹریٹ کریں", type="primary"):
        if urdu_text.strip() == "":
            st.warning("براہ کرم کچھ اردو متن درج کریں")
        else:
            with st.spinner("ٹرانسلٹریشن جاری ہے..."):
                # Transliterate
                transliteration = transliterator.transliterate(urdu_text)
                
                # Display result
                st.success("ٹرانسلٹریشن مکمل!")
                st.subheader("رومن انگریزی آؤٹ پٹ:")
                st.markdown(f"### {transliteration}")
                
                # Copy button
                st.code(transliteration, language="text")
    
    # About section
    st.markdown("---")
    st.markdown("### اس ایپ کے بارے میں")
    st.markdown("""
    یہ ایپ اردو متن کو رومن اسکرپٹ میں ٹرانسلٹریٹ کرنے کے لیے BiLSTM Seq2Seq ماڈل کا استعمال کرتی ہے۔
    ماڈل کو ریختہ اردو غزلوں کے ڈیٹا سیٹ پر تربیت دی گئی تھی۔
    """)

if __name__ == "__main__":
    main()