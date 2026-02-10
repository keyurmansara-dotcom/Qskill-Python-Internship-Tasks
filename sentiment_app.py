"""
QSkill Internship - Task 5 (Slab 2)
Flask Web Application for Sentiment Analysis
- Classifies text as Positive / Negative / Neutral
- Displays polarity and subjectivity scores
- Lexicon-based NLP (no external NLP libraries needed)
"""
import re, math
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

# ── Sentiment Lexicons ──────────────────────────────────
POSITIVE = {
    "excellent":1.0,"outstanding":1.0,"amazing":0.9,"fantastic":0.9,"superb":0.9,
    "wonderful":0.9,"brilliant":0.9,"exceptional":0.9,"phenomenal":0.9,"spectacular":0.9,
    "perfect":0.9,"incredible":0.9,"awesome":0.9,"great":0.8,"love":0.8,"loved":0.8,
    "beautiful":0.8,"magnificent":0.8,"marvelous":0.8,"extraordinary":0.9,
    "good":0.6,"nice":0.6,"happy":0.7,"pleased":0.6,"glad":0.6,"enjoy":0.65,
    "enjoyed":0.65,"satisfying":0.65,"satisfied":0.65,"positive":0.6,"fine":0.4,
    "helpful":0.6,"useful":0.6,"efficient":0.6,"effective":0.6,"impressive":0.75,
    "recommend":0.7,"recommended":0.7,"reliable":0.65,"trustworthy":0.65,
    "clever":0.6,"smart":0.6,"innovative":0.7,"creative":0.6,"inspiring":0.7,
    "ok":0.25,"okay":0.25,"decent":0.3,"acceptable":0.3,"adequate":0.3,"fair":0.2,
    "pleasant":0.55,"polite":0.45,"kind":0.55,"friendly":0.6,"warm":0.5,"caring":0.55,
    "best":0.9,"top":0.7,"favorite":0.8,"favourite":0.8,
}
NEGATIVE = {
    "terrible":1.0,"horrible":1.0,"awful":1.0,"dreadful":1.0,"disgusting":1.0,
    "atrocious":1.0,"abysmal":1.0,"appalling":1.0,"horrendous":0.95,"catastrophic":0.9,
    "disaster":0.9,"disastrous":0.9,"useless":0.85,"worthless":0.85,"pathetic":0.85,
    "deplorable":0.9,"unacceptable":0.8,"shocking":0.75,"outrageous":0.85,
    "bad":0.65,"poor":0.65,"wrong":0.55,"fail":0.7,"failed":0.7,"failure":0.7,
    "broken":0.7,"missing":0.5,"lacking":0.55,"weak":0.55,"slow":0.45,"delayed":0.5,
    "incomplete":0.6,"boring":0.6,"disappointed":0.75,"disappointing":0.75,
    "frustrating":0.75,"annoying":0.7,"annoyed":0.7,"angry":0.75,"upset":0.65,
    "unhappy":0.7,"sad":0.6,"hate":0.85,"hated":0.85,"dislike":0.65,"disliked":0.65,
    "waste":0.7,"wasted":0.7,"problem":0.55,"problems":0.55,"issue":0.5,"issues":0.5,
    "difficult":0.45,"complicated":0.45,"confusing":0.5,"misleading":0.65,"unreliable":0.7,
    "mediocre":0.45,"average":0.2,"bland":0.4,"stale":0.4,
}
BOOSTERS = {"very":1.3,"extremely":1.5,"really":1.25,"so":1.15,"absolutely":1.4,
            "incredibly":1.4,"super":1.3,"quite":1.1,"highly":1.3,"utterly":1.35}
NEGATORS = {"not","no","never","neither","nor","without","lack","lacking",
            "don't","doesn't","didn't","won't","wouldn't","couldn't","isn't","aren't"}
SUBJECTIVE = {"think","believe","feel","seems","appear","probably","maybe","perhaps",
              "opinion","personally","honestly","really","quite","rather","somewhat","i","my","we","our"}

def analyze_sentiment(text):
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()] or [text]
    all_tokens = re.findall(r"\b\w+\b", text.lower())
    word_count = len(all_tokens)
    scores = []
    for sent in sentences:
        tokens = re.findall(r"\b\w+\b", sent.lower())
        pos, neg, boost, negate = 0.0, 0.0, 1.0, False
        for tok in tokens:
            if tok in NEGATORS:      negate = True;  continue
            if tok in BOOSTERS:      boost  = BOOSTERS[tok]; continue
            if tok in POSITIVE:
                v = POSITIVE[tok] * boost
                (neg if negate else pos).__class__  # dummy
                if negate: neg += v * 0.7
                else:      pos += v
                boost, negate = 1.0, False
            elif tok in NEGATIVE:
                v = NEGATIVE[tok] * boost
                if negate: pos += v * 0.5
                else:      neg += v
                boost, negate = 1.0, False
        total = pos + neg
        scores.append((pos - neg) / total if total > 0 else 0.0)
    avg = math.tanh(sum(scores)/len(scores) * 2) if scores else 0.0
    avg = round(max(-1.0, min(1.0, avg)), 4)
    subj_cnt = sum(1 for t in all_tokens if t in SUBJECTIVE)
    sent_cnt = sum(1 for t in all_tokens if t in POSITIVE or t in NEGATIVE)
    subjectivity = round(min(1.0, (subj_cnt + sent_cnt*0.5) / max(word_count,1) * 3.5), 4)
    if avg > 0.05:      sentiment = "Positive"
    elif avg < -0.05:   sentiment = "Negative"
    else:               sentiment = "Neutral"
    pol_desc = ("strongly positive" if avg>0.6 else "moderately positive" if avg>0.2 else
                "slightly positive" if avg>0.05 else "strongly negative" if avg<-0.6 else
                "moderately negative" if avg<-0.2 else "slightly negative" if avg<-0.05 else "neutral/balanced")
    sub_desc = ("highly subjective" if subjectivity>0.6 else "moderately subjective" if subjectivity>0.3 else "mostly objective")
    interp = f"The text is <strong>{pol_desc}</strong> in tone and <strong>{sub_desc}</strong>."
    return {"sentiment":sentiment,"polarity":avg,"subjectivity":subjectivity,
            "word_count":word_count,"sentence_count":len(sentences),"interpretation":interp}

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>QSkill – Sentiment Analyzer</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',system-ui,sans-serif;min-height:100vh;
  background:linear-gradient(135deg,#1a1a2e,#16213e,#0f3460);
  display:flex;flex-direction:column;align-items:center;padding:40px 20px;color:#eee}
h1{font-size:2.2rem;font-weight:800;
  background:linear-gradient(90deg,#00d2ff,#7b2ff7);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  margin-bottom:6px;text-align:center}
.subtitle{color:#8899aa;font-size:.95rem;margin-bottom:36px;text-align:center}
.card{width:100%;max-width:680px;background:rgba(255,255,255,.05);
  backdrop-filter:blur(12px);border:1px solid rgba(255,255,255,.1);
  border-radius:20px;padding:36px;box-shadow:0 20px 60px rgba(0,0,0,.4)}
label{font-size:.9rem;font-weight:600;color:#aac;margin-bottom:8px;display:block}
textarea{width:100%;min-height:140px;resize:vertical;
  background:rgba(255,255,255,.07);border:1.5px solid rgba(255,255,255,.15);
  border-radius:12px;padding:14px 16px;color:#eee;font-size:1rem;
  font-family:inherit;transition:border-color .3s;outline:none}
textarea:focus{border-color:#00d2ff} textarea::placeholder{color:#556}
.btn-row{display:flex;gap:12px;margin-top:16px}
button{flex:1;padding:14px;border:none;border-radius:12px;font-size:1rem;font-weight:700;cursor:pointer;transition:all .25s}
#ab{background:linear-gradient(135deg,#00d2ff,#7b2ff7);color:#fff}
#ab:hover{transform:translateY(-2px);box-shadow:0 8px 24px rgba(123,47,247,.5)}
#cb{background:rgba(255,255,255,.08);color:#aaa;border:1.5px solid rgba(255,255,255,.1)}
#cb:hover{background:rgba(255,255,255,.14);color:#eee}
#result{margin-top:28px;display:none}
.badge{display:inline-flex;align-items:center;gap:10px;padding:12px 24px;
  border-radius:50px;font-size:1.4rem;font-weight:800;margin-bottom:24px}
.positive{background:rgba(0,230,118,.15);color:#00e676;border:1.5px solid #00e676}
.negative{background:rgba(255,82,82,.15);color:#ff5252;border:1.5px solid #ff5252}
.neutral {background:rgba(255,214,0,.15);color:#ffd600;border:1.5px solid #ffd600}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:20px}
.sc{background:rgba(255,255,255,.06);border-radius:14px;padding:18px;text-align:center}
.sc .lbl{font-size:.8rem;color:#889;text-transform:uppercase;letter-spacing:.07em;margin-bottom:6px}
.sc .val{font-size:2rem;font-weight:800}
.pp{color:#00e676}.np{color:#ff5252}.neu{color:#ffd600}
.br{margin-bottom:14px}
.bl{display:flex;justify-content:space-between;font-size:.82rem;color:#99a;margin-bottom:5px}
.bt{height:10px;border-radius:99px;background:rgba(255,255,255,.08);overflow:hidden}
.bf{height:100%;border-radius:99px;transition:width .6s ease}
.fp{background:linear-gradient(90deg,#00d2ff,#00e676)}
.fs{background:linear-gradient(90deg,#7b2ff7,#f72f8c)}
.db{background:rgba(255,255,255,.04);border-radius:12px;padding:16px;
  font-size:.88rem;color:#8899aa;line-height:1.7}
.db strong{color:#bbd}
.spin{display:none;width:22px;height:22px;margin:16px auto 0;
  border:3px solid rgba(255,255,255,.2);border-top-color:#00d2ff;
  border-radius:50%;animation:sp .7s linear infinite}
@keyframes sp{to{transform:rotate(360deg)}}
.ex{margin-top:16px} .ex p{font-size:.8rem;color:#667;margin-bottom:8px}
.eb{display:inline-block;margin:4px;padding:6px 12px;
  background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.12);
  border-radius:20px;font-size:.8rem;color:#99a;cursor:pointer;transition:all .2s}
.eb:hover{background:rgba(255,255,255,.14);color:#dde}
footer{margin-top:32px;font-size:.8rem;color:#445;text-align:center}
</style>
</head>
<body>
<h1>🧠 Sentiment Analyzer</h1>
<p class="subtitle">QSkill Python Internship &mdash; Flask + Custom NLP Engine</p>
<div class="card">
  <label for="ti">Enter text to analyze:</label>
  <textarea id="ti" placeholder="Type or paste any text here&#10;e.g. 'The product quality is excellent and I absolutely love it!'"></textarea>
  <div class="btn-row">
    <button id="ab" onclick="analyze()">&#9889; Analyze Sentiment</button>
    <button id="cb" onclick="clearAll()">&#x2715; Clear</button>
  </div>
  <div class="spin" id="sp"></div>
  <div class="ex">
    <p>&#128161; Try an example:</p>
    <span class="eb" onclick="setEx(this)">This product is absolutely amazing!</span>
    <span class="eb" onclick="setEx(this)">Terrible experience, very disappointed.</span>
    <span class="eb" onclick="setEx(this)">The weather today is fine.</span>
    <span class="eb" onclick="setEx(this)">I love the helpful staff. Really great service!</span>
    <span class="eb" onclick="setEx(this)">Broken and useless. Complete waste of money.</span>
  </div>
  <div id="result">
    <br/>
    <div id="badge" class="badge"></div>
    <div class="grid">
      <div class="sc"><div class="lbl">Polarity Score</div><div class="val" id="pv"></div>
        <div style="font-size:.78rem;color:#667;margin-top:4px">&minus;1.0 (neg) &rarr; 0 &rarr; +1.0 (pos)</div></div>
      <div class="sc"><div class="lbl">Subjectivity Score</div><div class="val" id="sv"></div>
        <div style="font-size:.78rem;color:#667;margin-top:4px">0.0 (objective) &rarr; 1.0 (subjective)</div></div>
    </div>
    <div class="br"><div class="bl"><span>Polarity (mapped to %)</span><span id="pp"></span></div>
      <div class="bt"><div class="bf fp" id="pb" style="width:0%"></div></div></div>
    <div class="br"><div class="bl"><span>Subjectivity</span><span id="sp2"></span></div>
      <div class="bt"><div class="bf fs" id="sb" style="width:0%"></div></div></div>
    <div class="db" id="db"></div>
  </div>
</div>
<footer>Flask &middot; Lexicon-Based NLP &middot; QSkill Internship 2026</footer>
<script>
async function analyze(){
  const text=document.getElementById('ti').value.trim();
  if(!text){alert('Please enter some text first.');return}
  document.getElementById('result').style.display='none';
  document.getElementById('sp').style.display='block';
  const r=await fetch('/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text})});
  const d=await r.json();
  document.getElementById('sp').style.display='none';
  if(d.error){alert('Error: '+d.error);return}
  const badge=document.getElementById('badge');
  const icons={Positive:'&#x1F60A;',Negative:'&#x1F61E;',Neutral:'&#x1F610;'};
  badge.innerHTML=icons[d.sentiment]+'&nbsp;&nbsp;'+d.sentiment;
  badge.className='badge '+d.sentiment.toLowerCase();
  const pc=d.polarity>0?'pp':d.polarity<0?'np':'neu';
  document.getElementById('pv').innerHTML='<span class="'+pc+'">'+d.polarity+'</span>';
  document.getElementById('sv').textContent=d.subjectivity;
  const polPct=Math.round((d.polarity+1)/2*100);
  const subPct=Math.round(d.subjectivity*100);
  document.getElementById('pb').style.width=polPct+'%';
  document.getElementById('sb').style.width=subPct+'%';
  document.getElementById('pp').textContent=polPct+'%';
  document.getElementById('sp2').textContent=subPct+'%';
  document.getElementById('db').innerHTML='<strong>Words:</strong> '+d.word_count+' &nbsp;|&nbsp; <strong>Sentences:</strong> '+d.sentence_count+'<br><strong>Interpretation:</strong> '+d.interpretation;
  document.getElementById('result').style.display='block';
}
function clearAll(){document.getElementById('ti').value='';document.getElementById('result').style.display='none';}
function setEx(el){document.getElementById('ti').value=el.textContent;analyze();}
document.getElementById('ti').addEventListener('keydown',e=>{if(e.ctrlKey&&e.key==='Enter')analyze();});
</script>
</body>
</html>"""

@app.route("/")
def index(): return render_template_string(HTML)

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    if not data or "text" not in data: return jsonify({"error":"No text provided"}),400
    text = data["text"].strip()
    if not text: return jsonify({"error":"Text is empty"}),400
    return jsonify(analyze_sentiment(text))

if __name__ == "__main__":
    print("╔══════════════════════════════════════════════╗")
    print("║   QSkill – Sentiment Analysis Web App        ║")
    print("║   Open: http://127.0.0.1:5000                ║")
    print("╚══════════════════════════════════════════════╝")
    app.run(debug=True, port=5000)
