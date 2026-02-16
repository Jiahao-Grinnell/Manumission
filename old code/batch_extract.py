import os, json, re, time
import requests
from requests.exceptions import ReadTimeout, ConnectionError

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:14b-instruct"   # change to "qwen2.5:14b" if needed

# Timeouts:
# - connect timeout: 10s
# - read timeout: 3600s (1 hour per call; adjust if you want)
REQUEST_TIMEOUT = (10, 3600)

# Retries if Ollama is slow or temporarily unresponsive
MAX_CALL_RETRIES = 3
RETRY_BACKOFF_SECONDS = 15  # waits 15s, 30s, 45s...

# --------- SLAVE-ONLY EXTRACTION PROMPT ----------
EXTRACT_PROMPT = """You are an information extraction engine working on historical OCR documents about slavery/manumission in the Persian Gulf region.

TASK
Extract ONLY enslaved persons (slaves) mentioned in the OCR text and each enslaved person's movement/journey as a sequence of places.

CRITICAL FILTERING
- Include a person ONLY if the text explicitly states or strongly implies the person is enslaved.
- Do NOT infer slavery purely from the person's name, nationality, ethnicity, or religion.
- Exclude non-slaves: masters/owners, buyers/sellers (unless the text says THEY are enslaved), officials (Political Resident, Residency Agent, Major, Captain), rulers/sheikhs, witnesses, generic roles.
- Exclude generic/unknown identifiers: "woman", "man", "slave" (without a personal name), "unnamed person", "agent of the English Government", "the Political Resident", etc.

HOW TO INFER "ENSLAVED" (use text evidence)
STRONG / EXPLICIT (include):
- Direct terms: "slave", "female slave", "boy", "girl", "concubine" in an ownership context
- Ownership language: "master", "owner", "belonged to", "property of", "his/her slave", "servant of" + master/ownership context
- Trade/capture: "bought", "sold", "purchased", "captured", "kidnapped", "carried off", "taken by force", "taken to [place] and sold"
- Manumission context: "manumission", "freed", "emancipated", "certificate of freedom", "deserves manumission", "runaway slave"

STRONG / IMPLIED (include):
- "took refuge" at Agency/Residency/Consulate specifically due to ill-treatment by a master or seeking protection/freedom
- "absconded/ran away" from a master/owner
- "presented before" authorities as a slave case (manumission/refuge/complaint) with master named
- Married to another slave ("a slave named X") while the speaker is owned

WEAK / AMBIGUOUS (exclude):
- "servant" or "worked for" without ownership/capture/manumission/refuge context
- generic “employee/worker” language

JOURNEY EXTRACTION (places only; dates when present)
For each enslaved person, extract a chronologically ordered list of movement steps (from → to), using the narrative order unless you have explicit dates to order with.
Include relevant locations such as:
- place of birth (as origin if stated)
- capture/kidnap location
- sale/purchase location
- ports/towns traveled through
- arrival place where the person was taken
- refuge location (e.g., Agency/Residency)
- ship names (H.M.S., S.S., steamer, dhow) are valid "locations" and must be preserved.

PLACE CLEANING
- Remove non-geographic placeholders: ∅, unknown, unclear, "on board" (unless it's a ship name like H.M.S. ...)
- Normalize obvious OCR variants when confident (e.g., Shargah→Sharjah, Debai→Dubai, Bushire/Bushehr, Ras al Khaimah, Umm al Quwain).
- Do not invent places.

DATES
- If an explicit date appears for a movement, output ISO if you can confidently convert (YYYY-MM-DD). If unsure, keep the original date string.
- If no explicit date for a step, set date=null and date_confidence="unknown".
- Do not invent dates.

EVIDENCE
- Every step must include an evidence quote (<=25 words) supporting that step.
- Also include enslaved_evidence: a short quote (<=25 words) showing why this person is enslaved.

OUTPUT
Return ONLY valid JSON (no markdown, no extra text). If there are no enslaved persons, return people: [].

JSON schema:
{{
  "doc_id": string,
  "document_date": string|null,
  "people": [
    {{
      "name": string,
      "role": string|null,
      "enslaved_status": "explicit"|"strong_inferred",
      "enslaved_evidence": string,
      "journeys": [
        {{
          "label": string|null,
          "steps": [
            {{"from": string|null, "to": string|null, "date": string|null,
             "date_confidence": "explicit"|"inferred"|"unknown",
             "evidence": string}}
          ]
        }}
      ]
    }}
  ]
}}

doc_id: "{doc_id}"

OCR TEXT:
<<<{ocr}>>>"""

REPAIR_PROMPT = """Fix the following so it is ONLY valid JSON matching the schema exactly.
Do not add new facts. Do not remove content unless required for valid JSON.
Keep enslaved_status and enslaved_evidence.

SCHEMA:
{{
  "doc_id": string,
  "document_date": string|null,
  "people": [
    {{
      "name": string,
      "role": string|null,
      "enslaved_status": "explicit"|"strong_inferred",
      "enslaved_evidence": string,
      "journeys": [
        {{
          "label": string|null,
          "steps": [
            {{"from": string|null, "to": string|null, "date": string|null,
             "date_confidence": "explicit"|"inferred"|"unknown",
             "evidence": string}}
          ]
        }}
      ]
    }}
  ]
}}

TEXT TO FIX:
<<<{bad}>>>"""

def call_ollama(prompt: str) -> str:
    """Calls Ollama with retries; avoids dying on a single slow doc."""
    last_err = None
    for attempt in range(1, MAX_CALL_RETRIES + 1):
        try:
            r = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0},
                },
                timeout=REQUEST_TIMEOUT,
            )
            r.raise_for_status()
            return r.json()["response"].strip()

        except (ReadTimeout, ConnectionError) as e:
            last_err = e
            wait = RETRY_BACKOFF_SECONDS * attempt
            print(f"  [WARN] Ollama timeout/connection issue (attempt {attempt}/{MAX_CALL_RETRIES}). Retrying in {wait}s...")
            time.sleep(wait)

    raise RuntimeError(f"Ollama call failed after {MAX_CALL_RETRIES} retries: {last_err}")

def extract_json(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
        return None

def validate_minimal(obj: dict) -> bool:
    if not isinstance(obj, dict):
        return False
    if "doc_id" not in obj or "people" not in obj:
        return False
    if not isinstance(obj["people"], list):
        return False

    for p in obj["people"]:
        if not isinstance(p, dict):
            return False
        if "name" not in p or "journeys" not in p:
            return False
        if not isinstance(p["journeys"], list):
            return False

        # Require enslaved fields
        if "enslaved_status" not in p or "enslaved_evidence" not in p:
            return False
        if p.get("enslaved_status") not in ("explicit", "strong_inferred"):
            return False
        if not isinstance(p.get("enslaved_evidence"), str) or not p.get("enslaved_evidence").strip():
            return False

    return True

def journey_line(step: dict) -> str:
    frm = step.get("from") or "∅"
    to = step.get("to") or "∅"
    date = step.get("date") or "∅"
    conf = step.get("date_confidence") or "∅"
    return f"{frm} → {to} | date: {date} ({conf})"

def make_text_report(obj: dict) -> str:
    """Text-only summary (no JSON). Includes enslaved_status and enslaved_evidence."""
    lines = []
    lines.append(f"doc_id: {obj.get('doc_id')}")
    lines.append(f"document_date: {obj.get('document_date')}")
    lines.append("")

    people = obj.get("people", [])
    lines.append(f"People extracted: {len(people)}")
    lines.append("")

    for p in people:
        name = p.get("name")
        role = p.get("role")
        enslaved_status = p.get("enslaved_status") or "∅"
        enslaved_evidence = (p.get("enslaved_evidence") or "").replace("\n", " ").strip() or "∅"

        header = f"- Name: {name} | enslaved_status: {enslaved_status}"
        if role:
            header += f" | Role: {role}"
        lines.append(header)

        lines.append(f'  enslaved_evidence: "{enslaved_evidence}"')

        journeys = p.get("journeys", [])
        if not journeys:
            lines.append("  (no journeys)")
            lines.append("")
            continue

        for j in journeys:
            steps = j.get("steps", [])
            if not steps:
                lines.append("  (no steps)")
            else:
                for s in steps:
                    lines.append("  " + journey_line(s))
        lines.append("")

    return "\n".join(lines)

def main(in_dir="ocr_text", out_dir="ocr_text_out", text_out_dir="ocr_text_out_text"):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(text_out_dir, exist_ok=True)

    for fn in sorted(os.listdir(in_dir)):
        if not fn.lower().endswith(".txt"):
            continue

        path = os.path.join(in_dir, fn)
        doc_id = os.path.splitext(fn)[0]

        out_json_path = os.path.join(out_dir, f"{doc_id}.json")
        out_txt_path = os.path.join(text_out_dir, f"{doc_id}.txt")

        # Skip if already processed
        if os.path.exists(out_json_path):
            print(f"[SKIP] {fn} (already processed: {doc_id}.json exists)")
            continue

        ocr = open(path, "r", encoding="utf-8", errors="ignore").read()

        # Optional: keep your keyword prefilter if desired; set to False to disable
        REQUIRE_RESIDENT_KEYWORD = False
        if REQUIRE_RESIDENT_KEYWORD and ("resident" not in ocr.lower()):
            print(f"[SKIP] {fn} (no 'resident')")
            continue

        try:
            print(f"[RUN ] {fn}")
            prompt = EXTRACT_PROMPT.format(doc_id=doc_id, ocr=ocr)
            resp = call_ollama(prompt)
            obj = extract_json(resp)

            if obj is None or not validate_minimal(obj):
                repaired = call_ollama(REPAIR_PROMPT.format(bad=resp))
                obj = extract_json(repaired)

            if obj is None or not validate_minimal(obj):
                print(f"[FAIL] {fn} (saved raw output)")
                with open(os.path.join(out_dir, f"{doc_id}.bad.txt"), "w", encoding="utf-8") as f:
                    f.write(resp)
                continue

            # Save JSON
            with open(out_json_path, "w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False, indent=2)

            # Save text-only report
            with open(out_txt_path, "w", encoding="utf-8") as f:
                f.write(make_text_report(obj))

            print(f"[OK  ] {fn} -> {doc_id}.json + {doc_id}.txt")

        except Exception as e:
            print(f"[ERR ] {fn} -> {type(e).__name__}: {e}")
            continue

if __name__ == "__main__":
    main()
