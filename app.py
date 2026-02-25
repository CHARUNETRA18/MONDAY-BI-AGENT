import os
import re
import json
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from monday_client import MondayClient
from groq import Groq
from typing import Optional, List, Dict, Any

load_dotenv()

st.set_page_config(page_title="Monday BI Agent (Groq)", layout="wide")
st.title("Monday BI Agent (Groq Chatbot)")

# ---------- Config ----------
DEALS_BOARD_ID = int(os.getenv("MONDAY_DEALS_BOARD_ID", "0"))
WO_BOARD_ID = int(os.getenv("MONDAY_WORK_ORDERS_BOARD_ID", "0"))
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not DEALS_BOARD_ID or not WO_BOARD_ID:
    st.error("Missing board IDs. Check .env for MONDAY_DEALS_BOARD_ID and MONDAY_WORK_ORDERS_BOARD_ID.")
    st.stop()

if not GROQ_API_KEY:
    st.error("Missing GROQ_API_KEY in .env")
    st.stop()

st.caption(f"Deals Board: {DEALS_BOARD_ID} | Work Orders Board: {WO_BOARD_ID}")

# ---------- Clients ----------
monday = MondayClient()
groq_client = Groq(api_key=GROQ_API_KEY)  # Groq Python SDK :contentReference[oaicite:1]{index=1}

# ---------- Deals extraction (your known IDs) ----------
def extract_deals(items: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in items:
        row = {
            "item_id": item.get("id"),
            "name": item.get("name"),
            "owner": None,
            "company": None,
            "status": None,
            "stage": None,
            "sector": None,
            "close_date": None,
            "amount": 0.0,
        }
        for col in item.get("column_values", []):
            cid = col.get("id")
            text = (col.get("text") or "").strip()

            if cid == "color_mm0xcybm":
                row["owner"] = text
            elif cid == "dropdown_mm0xv0t0":
                row["company"] = text
            elif cid == "color_mm0xrfdt":
                row["status"] = text
            elif cid == "color_mm0xp05x":
                row["stage"] = text
            elif cid == "color_mm0xaj5s":
                row["sector"] = text
            elif cid == "date_mm0xc342":
                row["close_date"] = text
            elif cid == "numeric_mm0x817":
                try:
                    row["amount"] = float(text) if text else 0.0
                except Exception:
                    row["amount"] = 0.0

        rows.append(row)

    df = pd.DataFrame(rows)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    df["close_date"] = pd.to_datetime(df["close_date"], errors="coerce")
    df["status_norm"] = df["status"].fillna("").str.lower().str.strip()
    df["stage_norm"] = df["stage"].fillna("").str.lower().str.strip()
    df["sector_norm"] = df["sector"].fillna("").str.lower().str.strip()
    return df

# ---------- Work Orders discovery (until we map columns) ----------
def work_orders_column_discovery(items: List[Dict[str, Any]], max_rows: int = 50) -> pd.DataFrame:
    seen = []
    for it in items[: min(len(items), 25)]:
        for cv in it.get("column_values", []):
            seen.append({
                "col_id": cv.get("id"),
                "type": cv.get("type"),
                "sample_text": (cv.get("text") or "")[:80]
            })
    if not seen:
        return pd.DataFrame(columns=["col_id", "type", "sample_text"])
    return pd.DataFrame(seen).drop_duplicates(subset=["col_id"]).sort_values("col_id").head(max_rows)

# ---------- Load data ----------
@st.cache_data(ttl=300)
def load_data():
    deals_items = monday.fetch_board_items(DEALS_BOARD_ID)
    wo_items = monday.fetch_board_items(WO_BOARD_ID)
    deals_df = extract_deals(deals_items)
    return deals_df, wo_items

deals_df, wo_items = load_data()
st.success(f"Loaded {len(deals_df)} deals and {len(wo_items)} work orders")

# ---------- “BI context” we will give to the LLM ----------
def build_bi_snapshot(df: pd.DataFrame) -> Dict[str, Any]:
    # simple founder-friendly metrics
    open_df = df[df["status_norm"].str.contains("open", na=False)]
    won_df = df[df["status_norm"].str.contains("won", na=False)]
    lost_df = df[df["status_norm"].str.contains("lost", na=False)]

    snapshot = {
        "counts": {
            "total_deals": int(len(df)),
            "open_deals": int(len(open_df)),
            "won_deals": int(len(won_df)),
            "lost_deals": int(len(lost_df)),
        },
        "amounts": {
            "open_pipeline": float(open_df["amount"].sum()),
            "won_amount": float(won_df["amount"].sum()),
            "lost_amount": float(lost_df["amount"].sum()),
        },
        "top_sectors_by_amount": (
            df.groupby("sector", dropna=False)["amount"].sum().sort_values(ascending=False).head(10).to_dict()
        ),
        "top_stages_by_amount": (
            df.groupby("stage", dropna=False)["amount"].sum().sort_values(ascending=False).head(10).to_dict()
        ),
        "data_quality": {
            "missing_close_date": int(df["close_date"].isna().sum()),
            "missing_sector": int(df["sector"].isna().sum()),
            "missing_stage": int(df["stage"].isna().sum()),
            "missing_status": int(df["status"].isna().sum()),
        }
    }
    return snapshot

bi_snapshot = build_bi_snapshot(deals_df)

# ---------- Groq chat ----------
SYSTEM_PROMPT = f"""
You are a founder-level Business Intelligence assistant for a company using monday.com.
You must answer using ONLY the provided BI_SNAPSHOT (aggregates) and WORK_ORDERS_SCHEMA (column samples).
Be concise, business-focused, and include caveats if data quality is weak.
If the user asks something that requires data not present in BI_SNAPSHOT, ask 1 clarifying question or say what extra field is needed.
"""

WORK_ORDERS_SCHEMA = work_orders_column_discovery(wo_items).to_dict(orient="records")

def groq_answer(user_question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "BI_SNAPSHOT:\n" + json.dumps(bi_snapshot, indent=2)},
        {"role": "user", "content": "WORK_ORDERS_SCHEMA (column id/type/sample):\n" + json.dumps(WORK_ORDERS_SCHEMA, indent=2)},
        {"role": "user", "content": "QUESTION:\n" + user_question},
    ]

    resp = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        temperature=0.2,
    )
    return resp.choices[0].message.content

# ---------- UI ----------
st.subheader("Chat")
if "chat" not in st.session_state:
    st.session_state.chat = []

for m in st.session_state.chat:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

user_msg = st.chat_input("Ask: pipeline this quarter, top sectors, risks, leadership update…")
if user_msg:
    st.session_state.chat.append({"role": "user", "content": user_msg})
    with st.chat_message("user"):
        st.markdown(user_msg)

    with st.chat_message("assistant"):
        try:
            answer = groq_answer(user_msg)
        except Exception as e:
            answer = f"Error calling Groq: {e}"
        st.markdown(answer)

    st.session_state.chat.append({"role": "assistant", "content": answer})

with st.expander("Deals table (debug)"):
    st.dataframe(deals_df[["name","amount","status","stage","sector","close_date","owner","company"]], width="stretch", height=420)

with st.expander("Work Orders column discovery (debug)"):
    st.dataframe(work_orders_column_discovery(wo_items), width="stretch", height=420)

