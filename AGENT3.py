
import os
import uuid
from datetime import datetime
import io
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st
import streamlit.components.v1 as components


FAQ_CSV = "faqs.csv"
ESCALATION_CSV = "escalations.csv"
FEEDBACK_CSV = "feedback.csv"
CHATLOG_CSV = "chat_logs.csv"
DRAFTS_CSV = "draft_faqs_from_escalations.csv"

DEFAULT_THRESHOLD = 0.45   # internal use only
DEFAULT_TOP_K = 3
TFIDF_MAX_FEATURES = 5000

# Admin password 
ADMIN_PASSWORD = "admin123"


def ensure_files():
    # create rich FAQ set if missing
    if not os.path.exists(FAQ_CSV):
        # Rich sample including multiple categories
        sample = [
            # Tracking
            ["How do I track my order?", "Once your order ships, we send a tracking link via email and also show it on the Orders page.", "Tracking", "order tracking,shipment"],
            ["how to track my order", "Once your order ships, we send a tracking link via email and also show it on the Orders page.", "Tracking", "order tracking"],
            ["My tracking link isn’t updating", "Tracking updates depend on courier scans. It can take up to 24–48 hours to reflect.", "Tracking", "tracking update delay"],
            # Payments
            ["My payment failed what can be done", "If the amount is deducted it will be refunded within 5–7 business days. Otherwise try another payment method.", "Payments", "payment failed,refund"],
            ["What payment methods are accepted?", "We accept major credit/debit cards, UPI, net banking, wallets, and COD in select locations.", "Payments", "payment methods,card,upi"],
            ["Is Cash on Delivery available?", "COD is available for select pin codes and order ranges; availability shows during checkout.", "Payments", "cod,cash on delivery"],
            ["Why was my payment declined?", "Check card details, sufficient balance, or try a different payment method. Sometimes banks decline without notice.", "Payments", "payment declined,error"],
            # Delivery
            ["Standard delivery times?", "Standard delivery typically takes 4–6 business days; Express 1–2 business days depending on location.", "Delivery", "delivery time,express"],
            ["Can I change my delivery date?", "Delivery date changes are not supported currently; timelines depend on courier availability.", "Delivery", "change delivery,date schedule"],
            ["Do you deliver on weekends?", "Deliveries depend on courier partners and location; some areas may have weekend delivery.", "Delivery", "weekend delivery,hours"],
            # Returns & Refunds
            ["How do I return my order?", "Go to the Returns section on your Orders page, choose the item, and print the return label.", "Returns & Refunds", "return order,label"],
            ["how do I return my product", "Go to the Returns section on your Orders page, choose the item, and print the return label.", "Returns & Refunds", "return product"],
            ["What is the return policy?", "You can return most items within 7 days of delivery if unused and in original packaging.", "Returns & Refunds", "return policy,refund"],
            ["When will I receive my refund?", "Refunds are processed to the original payment method within 5–7 business days after return receipt.", "Returns & Refunds", "refund timeline"],
            ["I received a damaged product", "We’re sorry. Go to Orders → select the item → raise Damaged/Defective return request for replacement or refund.", "Returns & Refunds", "damaged product,defective"],
            ["I received the wrong product", "Raise a Wrong Product return request from Orders; we will arrange pickup and send the correct item.", "Returns & Refunds", "wrong product,exchange"],
            # Order Issues
            ["How do I cancel my order?", "If your order has not shipped, cancel from the Orders page. After shipping, request a return.", "Order Issues", "cancel order,stop order"],
            ["Can I add items to an existing order?", "Adding items to an existing order is not supported. Please place a new order for additional items.", "Order Issues", "add item existing order"],
            ["My order was canceled automatically", "Orders may auto-cancel when payment isn't completed within the required time.", "Order Issues", "auto cancel order"],
            ["How do I change my address?", "Go to Address Book → Edit → Save. Use updated address during checkout.", "Account & Profile", "change address,edit address"],
            ["how do I change my phone number", "Go to Account → Profile → Edit Phone Number and verify using OTP.", "Account & Profile", "change phone number,edit phone"],
            ["Can I change my email linked to my account?", "Update your email from Account Settings → Personal Information.", "Account & Profile", "change email,update email"],
            # Account & Profile
            ["How do I reset my password?", "Use 'Forgot Password' on login and follow the verification sent to your registered email.", "Account & Profile", "reset password,forgot"],
            ["How do I update my saved address permanently?", "Go to Account Settings → Addresses to add or edit saved delivery locations.", "Account & Profile", "update address,saved address"],
            # Offers / Coupons
            ["How do I apply a promo code?", "Enter the promo code during checkout on the payment page and the discount will apply automatically.", "Offers / Coupons", "promo code,discount"],
            ["Why is my promo code not working?", "Promo code may be expired or not applicable to selected items or cart value; check terms.", "Offers / Coupons", "promo code error"],
            ["Can I use multiple promo codes?", "Only one promo code can be applied per order.", "Offers / Coupons", "multiple promo codes"],
            # Product Support
            ["Do you have a size chart?", "Yes, the detailed size chart is available on each product page under Size Guide.", "Product Support", "size chart,fit"],
            ["Do you offer gift wrapping?", "Yes, gift wrapping can be selected during checkout for eligible items.", "Product Support", "gift wrap"],
            ["Do you sell gift cards?", "Yes; digital and physical gift cards are available under the Gift Card section.", "Product Support", "gift card"],
        ]
        df = pd.DataFrame(sample, columns=["question","answer","category","tags"])
        df.to_csv(FAQ_CSV, index=False)

    # other support files
    if not os.path.exists(ESCALATION_CSV):
        pd.DataFrame(columns=["timestamp","ticket_id","user_question","top_match_question","top_score","context","status"]).to_csv(ESCALATION_CSV, index=False)
    if not os.path.exists(FEEDBACK_CSV):
        pd.DataFrame(columns=["timestamp","user_question","agent_answer","rating","notes"]).to_csv(FEEDBACK_CSV, index=False)
    if not os.path.exists(CHATLOG_CSV):
        pd.DataFrame(columns=["timestamp","role","text"]).to_csv(CHATLOG_CSV, index=False)


@st.cache_data(show_spinner=False)
def build_vectorizer_and_matrix(path=FAQ_CSV):
    df = pd.read_csv(path)
    for c in ["question","answer","category","tags"]:
        if c not in df.columns:
            df[c] = ""
    corpus = df["question"].astype(str).tolist()
    if len(corpus) == 0:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=TFIDF_MAX_FEATURES)
        matrix = vectorizer.fit_transform([""])
    else:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=TFIDF_MAX_FEATURES)
        matrix = vectorizer.fit_transform(corpus)
    return df, vectorizer, matrix

def force_recompute():
    try:
        build_vectorizer_and_matrix.clear()
    except Exception:
        pass
    return build_vectorizer_and_matrix(FAQ_CSV)


def get_top_k(query, vectorizer, matrix, faq_df, top_k=DEFAULT_TOP_K):
    q_vec = vectorizer.transform([query])
    sims = cosine_similarity(q_vec, matrix)[0]
    idxs = np.argsort(sims)[::-1][:top_k]
    results = []
    for i in idxs:
        results.append({
            "idx": int(i),
            "question": faq_df.iloc[i]["question"],
            "answer": faq_df.iloc[i]["answer"],
            "score": float(sims[i])
        })
    return results


def log_chat(role, text):
    df = pd.read_csv(CHATLOG_CSV)
    df = pd.concat([df, pd.DataFrame([{"timestamp": datetime.utcnow().isoformat(), "role": role, "text": text}])], ignore_index=True)
    df.to_csv(CHATLOG_CSV, index=False)

def log_feedback(user_question, agent_answer, rating, notes=""):
    df = pd.read_csv(FEEDBACK_CSV)
    df = pd.concat([df, pd.DataFrame([{"timestamp": datetime.utcnow().isoformat(), "user_question": user_question, "agent_answer": agent_answer, "rating": rating, "notes": notes}])], ignore_index=True)
    df.to_csv(FEEDBACK_CSV, index=False)

def create_escalation_ticket(user_question, top_match_question, top_score, context=""):
    ticket_id = f"T-{uuid.uuid4().hex[:8].upper()}"
    df = pd.read_csv(ESCALATION_CSV)
    new = {
        "timestamp": datetime.utcnow().isoformat(),
        "ticket_id": ticket_id,
        "user_question": user_question,
        "top_match_question": top_match_question,
        "top_score": float(top_score) if top_score is not None else "",
        "context": context,
        "status": "open"
    }
    df = pd.concat([df, pd.DataFrame([new])], ignore_index=True)
    df.to_csv(ESCALATION_CSV, index=False)
    return ticket_id


def inject_css(accent_hex="#0066FF"):
    css = f"""
    <style>
    :root {{ --bg:#071022; --card:#0e1724; --accent:{accent_hex}; --muted:#9fb0ff; --text:#e6eef8; }}
    .reportview-container, .main, .block-container {{ background-color:var(--bg); color:var(--text); }}
    .sidebar .sidebar-content {{ background-color:#061025; color:var(--text); }}
    .chat-container {{ background: linear-gradient(180deg, #071122 0%, #08121a 100%); padding:12px; border-radius:12px; }}
    .msg-user {{ background:#0f1724; color:var(--text); padding:10px 12px; border-radius:18px; display:inline-block; max-width:78%; }}
    .msg-agent {{ background:var(--card); color:var(--text); padding:10px 12px; border-radius:18px; display:inline-block; max-width:78%; border:1px solid rgba(255,255,255,0.03)}}
    .chat-box {{ height: 60vh; overflow-y:auto; padding:8px; }}
    .chip {{ background:#0b2a4a; color:var(--muted); padding:6px 10px; border-radius:18px; margin:4px; display:inline-block; cursor:pointer; }}
    .timestamp {{ font-size:10px; color:#9fb0ff; margin-left:8px; }}
    .small-muted {{ font-size:12px; color:#9fb0ff; }}
    .accent-btn > button {{ background: var(--accent); color: white; border-radius:8px; }}
    .sidebar .stDownloadButton>button {{ background: var(--accent); color: white; }}
    .stDownloadButton>button {{"border-radius:6px; padding:6px 8px;"}}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

def scroll_to_bottom_js():
    js = """
    <script>
    const chat = document.getElementById('chatbox');
    if (chat) { chat.scrollTop = chat.scrollHeight; }
    </script>
    """
    return js


def main():
    st.set_page_config(page_title="SupportAssistant", layout="wide")

    # accent color default
    if "accent" not in st.session_state:
        st.session_state.accent = "#0066FF"
    inject_css(accent_hex=st.session_state.accent)

    ensure_files()

    # load data + vectorizer
    faq_df, vectorizer, matrix = build_vectorizer_and_matrix(FAQ_CSV)

    # Sidebar: search, categories, admin login/logout
    st.sidebar.title("Help Center")
    st.sidebar.markdown("### Search FAQs")
    search_q = st.sidebar.text_input("Search", key="sidebar_search")

    st.sidebar.markdown("### Categories")
    # show categories from data
    cats = [c for c in faq_df["category"].dropna().unique().tolist() if str(c).strip() != ""]
    if cats:
        for c in cats:
            if st.sidebar.button(f"{c}"):
                st.session_state.selected_category = c

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Admin Login (private)")
    if "admin_authenticated" not in st.session_state:
        st.session_state.admin_authenticated = False

    if not st.session_state.admin_authenticated:
        pwd = st.sidebar.text_input("Password", type="password")
        if st.sidebar.button("Login"):
            if pwd == ADMIN_PASSWORD:
                st.session_state.admin_authenticated = True
                st.sidebar.success("Admin authenticated")
            else:
                st.sidebar.error("Wrong password")
    else:
        # Show logout button
        if st.sidebar.button("Logout"):
            st.session_state.admin_authenticated = False
            st.sidebar.success("Logged out")
        st.sidebar.markdown("**Admin Controls**")

        # Recompute vectorizer
        if st.sidebar.button("Recompute vectorizer (immediate)"):
            faq_df, vectorizer, matrix = force_recompute()
            st.sidebar.success("Vectorizer rebuilt from the current faqs.csv")

        # Upload new FAQs (admin only)
        uploaded = st.sidebar.file_uploader("Upload new faqs.csv (admin only)", type=["csv"])
        if uploaded is not None:
            try:
                df_up = pd.read_csv(uploaded)
                if "question" not in df_up.columns or "answer" not in df_up.columns:
                    st.sidebar.error("CSV must contain 'question' and 'answer' columns.")
                else:
                    df_up.to_csv(FAQ_CSV, index=False)
                    faq_df, vectorizer, matrix = force_recompute()
                    st.sidebar.success("Uploaded faqs.csv and rebuilt vectorizer.")
            except Exception as e:
                st.sidebar.error(f"Upload failed: {e}")

        st.sidebar.markdown("**Downloads**")
        # Download files
        if os.path.exists(FAQ_CSV):
            with open(FAQ_CSV, "rb") as f:
                faq_bytes = f.read()
            st.sidebar.download_button("Download faqs.csv", data=faq_bytes, file_name=FAQ_CSV, mime="text/csv")
        if os.path.exists(ESCALATION_CSV):
            with open(ESCALATION_CSV, "rb") as f:
                esc_bytes = f.read()
            st.sidebar.download_button("Download escalations.csv", data=esc_bytes, file_name=ESCALATION_CSV, mime="text/csv")
        if os.path.exists(FEEDBACK_CSV):
            with open(FEEDBACK_CSV, "rb") as f:
                feed_bytes = f.read()
            st.sidebar.download_button("Download feedback.csv", data=feed_bytes, file_name=FEEDBACK_CSV, mime="text/csv")
        if os.path.exists(CHATLOG_CSV):
            with open(CHATLOG_CSV, "rb") as f:
                chat_bytes = f.read()
            st.sidebar.download_button("Download chat_logs.csv", data=chat_bytes, file_name=CHATLOG_CSV, mime="text/csv")

    st.sidebar.markdown("---")
    st.sidebar.markdown("Quick tips:")
    st.sidebar.markdown("- Press **Enter** to send message.\n- Click a category or search result to send it into chat.")

    # Main layout
    left, right = st.columns([3,1])

    with left:
        st.markdown("## SmartAgent:Your Query Solver")
        st.markdown("Ask about orders, shipping, returns, payments and more.")

        # Suggested chips area: category-driven, search-driven, or random
        if "selected_category" in st.session_state and st.session_state.selected_category:
            cat = st.session_state.selected_category
            st.markdown(f"### Suggested from **{cat}**")
            sample_df = faq_df[faq_df["category"] == cat].head(6)
        elif search_q and search_q.strip() != "":
            st.markdown(f"### Search results for **{search_q}**")
            results = get_top_k(search_q, vectorizer, matrix, faq_df, top_k=6)
            # present results with question text
            sample_df = pd.DataFrame(results)[["question","answer","score"]]
        else:
            st.markdown("### Suggested articles")
            sample_df = faq_df.sample(min(6, len(faq_df))) if len(faq_df) > 0 else pd.DataFrame(columns=faq_df.columns)

        # Render suggestion buttons
        for i, row in sample_df.iterrows():
            # handle row if dict-like from search results
            qtext = row["question"] if "question" in row else row if isinstance(row, str) else row["question"]
            btn_key = f"sugg_{i}"
            if st.button(qtext, key=btn_key):
                # send to chat
                if "chat_history" not in st.session_state:
                    st.session_state.chat_history = []
                st.session_state.chat_history.append(("user", qtext))
                log_chat("user", qtext)
                # answer immediately
                results_local = get_top_k(qtext, vectorizer, matrix, faq_df, top_k=DEFAULT_TOP_K)
                top = results_local[0] if results_local else None
                conf = top["score"] if top else 0.0
                if top and conf >= DEFAULT_THRESHOLD:
                    answer_text = top["answer"]  # no confidence shown
                    st.session_state.chat_history.append(("agent", answer_text))
                    log_chat("agent", answer_text)
                    st.session_state.last_agent_answer = answer_text
                    st.session_state.last_user_question = qtext
                else:
                    ticket = create_escalation_ticket(qtext, top["question"] if top else "", conf, "")
                    esc_msg = f"I’m not confident to answer fully — I created a support ticket {ticket} for you. Our team will follow up."
                    st.session_state.chat_history.append(("agent", esc_msg))
                    log_chat("agent", esc_msg)
                # refresh UI to show new messages and scroll
                try:
                    st.rerun()
                except Exception:
                    try:
                        st.experimental_rerun()
                    except Exception:
                        pass

        st.markdown("---")

        # Chat history box
        st.markdown("<div id='chatbox' class='chat-box chat-container'>", unsafe_allow_html=True)
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []
        for role, text in st.session_state.chat_history:
            if role == "user":
                st.markdown(f"<div style='text-align:right;margin:6px'><span class='msg-user'>{text}</span></div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div style='text-align:left;margin:6px'><span class='msg-agent'>{text}</span></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        components.html(scroll_to_bottom_js(), height=10)

        # Input box
        def _on_send():
            q = st.session_state.get("message_input", "").strip()
            if q == "":
                return
            if "chat_history" not in st.session_state:
                st.session_state.chat_history = []
            st.session_state.chat_history.append(("user", q))
            log_chat("user", q)
            # compute answer
            results_local = get_top_k(q, vectorizer, matrix, faq_df, top_k=DEFAULT_TOP_K)
            top = results_local[0] if results_local else None
            conf = top["score"] if top else 0.0
            if top and conf >= DEFAULT_THRESHOLD:
                answer_text = top["answer"]  # no visible confidence
                st.session_state.chat_history.append(("agent", answer_text))
                log_chat("agent", answer_text)
                st.session_state.last_agent_answer = answer_text
                st.session_state.last_user_question = q
            else:
                ticket = create_escalation_ticket(q, top["question"] if top else "", conf, "")
                esc_msg = f"I’m not confident to answer fully — I created a support ticket {ticket} for you. Our team will follow up."
                st.session_state.chat_history.append(("agent", esc_msg))
                log_chat("agent", esc_msg)
            st.session_state.message_input = ""

        st.text_input("", key="message_input", placeholder="Type a message and press Enter", on_change=_on_send)

        # Feedback + transcript
        if "last_agent_answer" in st.session_state:
            c1, c2, c3 = st.columns([1,1,3])
            with c1:
                if st.button("👍", key="fb_up"):
                    q = st.session_state.get("last_user_question","")
                    a = st.session_state.get("last_agent_answer","")
                    log_feedback(q, a, "up")
                    st.success("Thanks for the feedback!")
            with c2:
                if st.button("👎", key="fb_down"):
                    q = st.session_state.get("last_user_question","")
                    a = st.session_state.get("last_agent_answer","")
                    log_feedback(q, a, "down")
                    st.warning("Feedback recorded.")
            with c3:
                if st.button("Download transcript"):
                    txt = ""
                    for role, t in st.session_state.chat_history:
                        txt += f"{role.upper()}: {t}\n"
                    st.download_button("Download transcript", data=txt.encode("utf-8"), file_name="chat_transcript.txt", mime="text/plain")

    # Right column: info / analytics (only visible if admin logged in)
    with right:
        st.markdown("### Info")
        st.markdown(f"- FAQ rows: **{len(faq_df)}**")
        if st.session_state.get("admin_authenticated", False):
            edf = pd.read_csv(ESCALATION_CSV) if os.path.exists(ESCALATION_CSV) else pd.DataFrame()
            fdf = pd.read_csv(FEEDBACK_CSV) if os.path.exists(FEEDBACK_CSV) else pd.DataFrame()
            st.markdown(f"- Escalations: **{len(edf)}**")
            st.markdown(f"- Feedback entries: **{len(fdf)}**")
            if st.button("Show escalations"):
                if len(edf) > 0:
                    st.dataframe(edf.sort_values(by="timestamp", ascending=False).head(50))
                else:
                    st.info("No escalations.")
            if st.button("Show feedback"):
                if len(fdf) > 0:
                    st.dataframe(fdf.sort_values(by="timestamp", ascending=False).head(50))
                else:
                    st.info("No feedback yet.")
        else:
            st.markdown("- Admin analytics are hidden (login required).")

# Entrypoint
if __name__ == "__main__":
    ensure_files()
    main()
