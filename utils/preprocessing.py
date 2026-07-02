import re

# ============================================================
# SLANG DICTIONARY
# Identik dengan notebook FIX_CODE_RESULT
# ============================================================
SLANG_DICT = {
    "yg": "yang", "dgn": "dengan", "bgt": "banget", "bgtt": "banget",
    "knp": "kenapa", "krn": "karena", "g": "tidak", "ga": "tidak",
    "gak": "tidak", "nggak": "tidak", "enggak": "tidak", "tdk": "tidak",
    "klo": "kalau", "kalo": "kalau", "kl": "kalau", "sm": "sama",
    "sma": "sama", "sampe": "sampai", "ampe": "sampai", "bkin": "bikin",
    "bwt": "buat", "jd": "jadi", "jg": "juga", "org": "orang",
    "dr": "dari", "trs": "terus", "trus": "terus", "udh": "sudah",
    "udah": "sudah", "blm": "belum", "sdh": "sudah", "aja": "saja",
    "doang": "saja", "pls": "tolong", "plis": "tolong", "please": "tolong",
    "jelek": "buruk", "jelekk": "buruk", "mantap": "bagus", "keren": "bagus",
    "kereen": "bagus", "baguss": "bagus", "apk": "aplikasi", "app": "aplikasi",
    "game": "permainan", "gm": "permainan", "lag": "lambat", "ngelag": "lambat",
    "lemot": "lambat", "error": "gangguan", "eror": "gangguan", "bug": "gangguan",
    "login": "masuk", "logout": "keluar", "akun": "account",
    "servernya": "server", "updet": "update", "updatee": "update",
    "parahh": "parah", "seruuu": "seru", "seruu": "seru",
    "gabisa": "tidak bisa", "gbs": "tidak bisa", "gaboleh": "tidak boleh",
    "gabagus": "tidak bagus", "males": "malas", "nyebelin": "menyebalkan",
    "kesel": "kecewa", "seneng": "senang", "sy": "saya", "gw": "saya",
    "gua": "saya", "gue": "saya", "lu": "kamu", "loe": "kamu",
    "km": "kamu", "kmu": "kamu", "tmn": "teman", "temen": "teman",
    "makasih": "terima kasih", "thx": "terima kasih", "thanks": "terima kasih",
    "wkwk": "", "wkwwk": "", "haha": "", "hehe": "", "xd": "",
    # tambahan yang ada di versi lama
    "gk": "tidak", "nggk": "tidak", "dg": "dengan", "tp": "tapi",
    "jgn": "jangan", "hrs": "harus", "msh": "masih", "pdhl": "padahal",
    "krna": "karena", "utk": "untuk", "bnyk": "banyak", "sdkt": "sedikit",
}

# ============================================================
# STOPWORD LIST
# Gabungan NLTK indonesian + custom list dari notebook
# ============================================================
STOPWORDS_ID = set([
    # NLTK indonesian stopwords subset
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk",
    "tidak", "ada", "pada", "saya", "kamu", "dia", "kami", "kita", "mereka",
    "adalah", "atau", "juga", "sudah", "akan", "bisa", "dalam", "oleh",
    "karena", "jadi", "kalau", "tapi", "lagi", "biar", "supaya", "agar",
    "mau", "maka", "telah", "lebih", "sangat", "banyak", "satu", "dua",
    # custom dari notebook
    "nya", "sih", "deh", "dong", "ya", "yg", "ga", "gak", "nggak",
    "aja", "kok", "nih", "lah", "tau", "udah", "udh", "kalo",
    "kalau", "banget", "bgt", "biar", "buat", "jadi", "kayak",
    "kaya", "dah", "tuh", "kan", "mah", "weh", "woi",
    "bro", "min", "admin", "please", "pls", "plis", "ok", "oke",
    "iya", "iyaa", "wkwk", "haha", "hehe", "anjir", "anjay",
    "mantap", "bagus", "game", "roblox", "apk", "aplikasi",
    "main", "bermain", "login", "akun", "update", "server",
    "dll", "dst", "etc", "nyaa", "yah", "loh", "cukup",
    "lebih", "kurang", "masih", "sudah", "belum", "terlalu",
    "sangat", "bisa", "dapat", "ada", "jadi", "semoga",
    "tolong", "mohon", "karena", "biar", "supaya",
    # tambahan
    "bikin", "buat", "sama", "terus", "saja",
    "orang", "jangan", "harus", "padahal", "antara", "punya",
    "sering", "baru", "lama", "jarang", "malah", "bahkan", "sampai",
    "hingga", "setelah", "sebelum", "waktu", "saat", "ketika",
    "sedang", "pernah", "selalu", "kadang", "mungkin", "seperti",
    "buruk", "baik", "jelek", "masuk", "keluar", "account",
])


# ============================================================
# PREPROCESSING FUNCTIONS
# Setiap tahap identik dengan notebook FIX_CODE_RESULT
# ============================================================

def clean_text(text: str) -> str:
    """Tahap 1: Cleaning – hapus URL, mention, angka, tanda baca."""
    text = str(text)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)   # hanya sisakan huruf
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def case_fold(text: str) -> str:
    """Tahap 2: Case Folding – semua huruf kecil."""
    return text.lower()


def normalize_text(text: str) -> str:
    """Tahap 3: Normalisasi slang menggunakan SLANG_DICT."""
    words      = text.split()
    normalized = [SLANG_DICT.get(word, word) for word in words]
    return ' '.join(normalized).strip()


def remove_stopwords(text: str) -> str:
    """Tahap 4: Stopword Removal – hapus kata-kata umum."""
    words    = text.split()
    filtered = [w for w in words if w not in STOPWORDS_ID and len(w) > 1]
    return ' '.join(filtered)


def stem_text(text: str) -> str:
    """
    Tahap 5: Stemming dengan Sastrawi.
    Identik notebook: factory.create_stemmer().stem(text)
    """
    try:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        factory = StemmerFactory()
        stemmer = factory.create_stemmer()
        return stemmer.stem(text)
    except ImportError:
        # Fallback sederhana jika Sastrawi tidak terpasang
        words   = text.split()
        stemmed = []
        for word in words:
            for suffix in ['kan', 'an', 'i', 'me', 'di', 'ke', 'ter', 'ber', 'pe', 'se']:
                if word.endswith(suffix) and len(word) > len(suffix) + 2:
                    word = word[:-len(suffix)]
                    break
            stemmed.append(word)
        return ' '.join(stemmed)


def preprocess_text(text: str) -> str:
    """Full preprocessing pipeline – mengembalikan teks final (steming_data)."""
    text = clean_text(text)
    text = case_fold(text)
    text = normalize_text(text)
    text = remove_stopwords(text)
    text = stem_text(text)
    return text


def preprocess_step_by_step(text: str) -> dict:
    """
    Mengembalikan dict dengan hasil setiap tahap preprocessing.
    Digunakan untuk menampilkan detail proses di UI.
    """
    steps = {}
    steps['original'] = text

    cleaned = clean_text(text)
    steps['cleaning'] = cleaned

    cased = case_fold(cleaned)
    steps['case_folding'] = cased

    normalized = normalize_text(cased)
    steps['normalisasi'] = normalized

    no_stop = remove_stopwords(normalized)
    steps['stopword_removal'] = no_stop

    stemmed = stem_text(no_stop)
    steps['stemming'] = stemmed

    steps['final'] = stemmed
    return steps
