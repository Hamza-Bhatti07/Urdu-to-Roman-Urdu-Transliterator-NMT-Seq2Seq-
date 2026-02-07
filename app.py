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

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Urdu → Roman AI",
    page_icon="📝",
    layout="centered"
)

# --- CUSTOM CSS FOR AESTHETICS ---
st.markdown("""
<style>
    /* Hide the Streamlit main menu and footer for a cleaner look */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Style the chat container */
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Define device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- STATE MANAGEMENT ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- MODEL CLASSES ---
# (These classes are identical to your training code)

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

# --- CACHED MODEL LOADING ---

@st.cache_resource
def load_deployment_model():
    try:
        # 1. DOWNLOAD/LOCATE MODEL
        # This downloads the file to a local cache managed by HF
        # We use a spinner in the main loop, so we print to logs here
        print(f"Downloading model from Hugging Face: {HF_REPO_ID}...")
        model_path = hf_hub_download(repo_id=HF_REPO_ID, filename=MODEL_FILENAME)
        
        # 2. LOCATE TOKENIZER
        # Try local first, then download
        tokenizer_path = TOKENIZER_FILENAME
        
        if not os.path.exists(tokenizer_path):
            try:
                print("Downloading tokenizer from Hugging Face...")
                tokenizer_path = hf_hub_download(repo_id=HF_REPO_ID, filename=TOKENIZER_FILENAME)
            except Exception:
                return None

        # 3. LOAD TOKENIZER
        tokenizer = BPETokenizer.load(tokenizer_path)
        
        # 4. LOAD MODEL CHECKPOINT
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        
        # Get vocab size
        if 'vocab_size' in checkpoint:
            vocab_size = checkpoint['vocab_size']
        else:
            vocab_size = len(tokenizer.token_to_id)
        
        PAD_ID = tokenizer.token_to_id.get("[PAD]", 0)
        
        # Get config
        if 'config' in checkpoint:
            config = checkpoint['config']
        else:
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
        
        # Load state
        encoder.load_state_dict(checkpoint['encoder'])
        decoder.load_state_dict(checkpoint['decoder'])
        encoder.to(device)
        decoder.to(device)
        
        return Transliterator(encoder, decoder, tokenizer, device, config["num_layers_dec"])

    except Exception as e:
        print(f"Error loading: {e}")
        return None

# --- MAIN APPLICATION LOGIC ---

def main():
    # 1. Header Area
    st.markdown("### 📝 Urdu to Roman Urdu AI")
    st.caption("A Seq2Seq Deep Learning Model trained on Rekhta Poetry.")
    
    # 2. Load Model
    with st.spinner("Connecting to Neural Network..."):
        transliterator = load_deployment_model()
        
    if transliterator is None:
        st.error("⚠️ System Error: Could not load the model. Please check logs.")
        st.stop()

    # 3. Sidebar (Examples & Options)
    with st.sidebar:
        st.header("Try Examples")
        st.markdown("Click an example to run:")
        
        example_prompts = [
            "یہ ایک خوبصورت دن ہے",
            "آپ کا نام کیا ہے؟",
            "زندگی ایک سفر ہے",
            "میرا نام علاء الدین ہے",
            "محبت ہی سب کچھ ہے"
        ]
        
        # If an example is clicked, add it to chat history immediately
        for ex in example_prompts:
            if st.button(ex, key=ex):
                st.session_state.messages.append({"role": "user", "content": ex})
                # Generate response immediately for the button click
                with st.spinner("Translating..."):
                    response = transliterator.transliterate(ex)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                st.rerun()

        st.markdown("---")
        if st.button("🗑️ Clear History"):
            st.session_state.messages = []
            st.rerun()

    # 4. Chat Interface (Display History)
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                st.markdown(f"**Roman Urdu:** {message['content']}")
                # Add a small copy block for utility
                st.code(message['content'], language="text")
            else:
                st.write(message["content"])

    # 5. Input Area (Bottom - Handles 'Enter' key)
    # This automatically sits at the bottom like ChatGPT/Gemini
    if prompt := st.chat_input("Type Urdu text here..."):
        # Add user message to state and display
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        # Generate and display response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response_text = transliterator.transliterate(prompt)
                
                st.markdown(f"**Roman Urdu:** {response_text}")
                st.code(response_text, language="text")
                
                # Save to state
                st.session_state.messages.append({"role": "assistant", "content": response_text})

if __name__ == "__main__":
    main()
