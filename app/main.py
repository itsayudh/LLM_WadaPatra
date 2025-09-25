from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
import torch
import torch.nn.functional as F
import sentencepiece as spm
import pickle
from pathlib import Path

from models.gpt_like import GPT, GPTConfig
from scripts.retriever import BM25Retriever

app = FastAPI(title="Citizen Charter Assistant")

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- Load tokenizer ----------------
sp = spm.SentencePieceProcessor()
sp.load("tokenizer/spm.model")

# ---------------- Load model ----------------
ckpt = torch.load("checkpoints/best_model.pt", map_location=device)
config = GPTConfig(**ckpt["config"])
model = GPT(config).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# ---------------- Load retriever ----------------
retriever = None
if Path("retriever.pkl").exists():
    with open("retriever.pkl", "rb") as f:
        retriever: BM25Retriever = pickle.load(f)


# ---------------- Helper functions ----------------
def top_k_top_p_filtering(logits, top_k=0, top_p=1.0, filter_value=-1e9):
    logits = logits.clone()

    if top_k > 0:
        topk_vals, _ = torch.topk(logits, top_k)
        min_topk = topk_vals[-1]
        logits[logits < min_topk] = filter_value

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[0] = False
        indices_to_remove = sorted_indices_to_remove.scatter(
            0, sorted_indices, sorted_indices_to_remove
        )
        logits[indices_to_remove] = filter_value

    return logits


def generate_answer(
    question,
    max_tokens=128,
    temperature=0.9,
    top_k=50,
    top_p=0.9,
    repetition_penalty=1.2,
    no_repeat_ngram_size=3,
):
    """Generate structured answer from the model with fallback."""

    # Structured prompt template
    prompt = f"""
Answer the following citizen charter question.

Always reply in this exact format:
Documents: ...
Fee: ...
Processing time: ...
Responsible office: ...
If you don’t know, reply: "मलाई थाहा छैन।"

Q: {question}
A:
"""

    input_ids = torch.tensor([sp.encode(prompt, out_type=int)], dtype=torch.long).to(device)
    generated = input_ids.clone()
    input_len = generated.size(1)

    def has_repeat_ngram(generated_ids, n):
        if n <= 0:
            return False
        seq = generated_ids.tolist()
        if len(seq) < n * 2:
            return False
        last = tuple(seq[-n:])
        prev = [tuple(seq[i : i + n]) for i in range(len(seq) - n)]
        return last in prev

    with torch.no_grad():
        for _ in range(max_tokens):
            logits, _ = model(generated)  # [1, T, V]
            next_logits = logits[:, -1, :].squeeze(0)  # [V]

            # repetition penalty
            if repetition_penalty != 1.0:
                seen = set(generated[0].tolist())
                for t in seen:
                    next_logits[t] = next_logits[t] / repetition_penalty

            # top-k / top-p filtering
            filtered_logits = top_k_top_p_filtering(
                next_logits, top_k=top_k, top_p=top_p
            )
            filtered_logits = filtered_logits / max(1e-8, temperature)
            probs = F.softmax(filtered_logits, dim=-1)

            # sample token (ensure [1,1])
            next_token = torch.multinomial(probs, num_samples=1).view(1, 1).to(device)

            # block repeated ngrams
            gen_candidate = torch.cat([generated, next_token], dim=1)[0]
            if no_repeat_ngram_size > 0 and has_repeat_ngram(gen_candidate, no_repeat_ngram_size):
                sorted_idx = torch.argsort(probs, descending=True)
                for idx in sorted_idx:
                    cand = torch.cat([generated, idx.view(1, 1).to(device)], dim=1)[0]
                    if not has_repeat_ngram(cand, no_repeat_ngram_size):
                        next_token = idx.view(1, 1).to(device)  # [1,1]
                        break

            generated = torch.cat((generated, next_token), dim=1)

            if next_token.item() == sp.eos_id():
                break

            # break if same token repeated many times
            if generated.size(1) - input_len > 5:
                last_ids = generated[0, -4:].tolist()
                if len(set(last_ids)) == 1:
                    break

    # decode only the generated part (not the prompt)
    out_ids = generated[0, input_len:].tolist()
    if len(out_ids) == 0:
        return "मलाई थाहा छैन।"

    decoded = sp.decode(out_ids)
    decoded = " ".join(decoded.split())

    # Ensure fallback if nonsense
    if not any(key in decoded for key in ["Documents", "Fee", "Processing time", "Responsible office",
                                          "कागजात", "शुल्क", "प्रक्रिया समय", "जिम्मेवार कार्यालय"]):
        return "मलाई थाहा छैन।"

    return decoded.strip()


def rag_answer(query, k=3):
    retrieved = retriever.query(query, k=k)
    context_snippets = " ".join([doc for doc, _ in retrieved])
    enriched_q = f"{query}\n\nContext: {context_snippets}"
    answer = generate_answer(enriched_q, max_tokens=128)
    return answer, retrieved


# ---------------- Routes ----------------
@app.get("/", response_class=HTMLResponse)
def index():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Citizen Charter Assistant</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            #chat { border: 1px solid #ccc; padding: 10px; height: 400px; overflow-y: auto; }
            .user { color: blue; }
            .bot { color: green; margin-bottom: 10px; }
            .citation { font-size: small; color: gray; }
        </style>
    </head>
    <body>
        <h2>Citizen Charter Assistant</h2>
        <div>
            Mode: 
            <select id="mode">
                <option value="closed">Closed-Book</option>
                <option value="rag">RAG</option>
            </select>
        </div>
        <div id="chat"></div>
        <input id="q" type="text" size="60" placeholder="Ask a question..." />
        <button onclick="send()">Send</button>

        <script>
        async function send() {
            let q = document.getElementById("q").value;
            let mode = document.getElementById("mode").value;
            let chat = document.getElementById("chat");

            chat.innerHTML += "<div class='user'><b>You:</b> " + q + "</div>";

            let resp = await fetch("/chat", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({question: q, mode: mode})
            });
            let data = await resp.json();

            chat.innerHTML += "<div class='bot'><b>Bot:</b> " + data.answer + "</div>";
            if (data.citations) {
                data.citations.forEach((c, i) => {
                    chat.innerHTML += "<div class='citation'>[" + (i+1) + "] " + c.slice(0,150) + "...</div>";
                });
            }

            chat.scrollTop = chat.scrollHeight;
            document.getElementById("q").value = "";
        }
        </script>
    </body>
    </html>
    """


@app.post("/chat")
async def chat(req: Request):
    data = await req.json()
    question = data.get("question", "")
    mode = data.get("mode", "closed")

    if not question:
        return JSONResponse({"answer": "⚠️ No question provided."})

    if mode == "rag" and retriever is not None:
        answer, retrieved = rag_answer(question)
        citations = [doc for doc, _ in retrieved]
        return JSONResponse({"answer": answer, "citations": citations})
    else:
        answer = generate_answer(question, max_tokens=128)
        return JSONResponse({"answer": answer})
