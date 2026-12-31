"""Conservative routing: only whole-document overview intents bypass query similarity."""
import re
import unicodedata


def normalize_question(question: str) -> str:
    question = unicodedata.normalize("NFKC", question).strip()
    return re.sub(r"\s+", " ", question)


def is_overview_question(question: str) -> bool:
    q = normalize_question(question).casefold()
    q = q.replace("’", "'").replace("what's", "what is").replace("whats", "what is")
    q = re.sub(r"[?!।.]+$", "", q).strip()
    q = re.sub(r"^(?:please\s+|can you\s+|could you\s+)", "", q)
    q = re.sub(r"\s+please$", "", q)
    # Full matches are intentional: "what is the summary of Python loops" remains Q&A.
    patterns = (
        r"(?:summary|overview|summarize|summarise)",
        r"(?:summary|overview) of (?:(?:this|the|my|uploaded)\s+)*(?:pdf|document|file|notes)",
        r"(?:tell me|explain|give me information) about (?:this|the|my) (?:pdf|document|file|notes)",
        r"what is (?:written|mentioned|covered) in (?:this|the|my) (?:pdf|document|file|notes)",
        r"(?:show|list)(?: me)? (?:the )?(?:contents|content) of (?:this|the|my) (?:pdf|document|file|notes)",
        r"(?:summarize|summarise|briefly explain|describe|explain)\s+(?:(?:this|the|my|uploaded)\s+)*(?:pdf|document|file|content|notes|it)",
        r"(?:give|show|write|provide)(?:\s+me)?\s+(?:a\s+|the\s+)?(?:brief\s+|short\s+)?(?:summary|overview)(?:\s+of\s+(?:(?:this|the|my|uploaded)\s+)*(?:pdf|document|file|notes|it))?",
        r"what (?:is|are) (?:the )?(?:main |key )?(?:content|contents|topics|points)(?:\s+(?:here|in (?:this|the|my) (?:pdf|document|file|notes)|covered(?: in (?:this|the) (?:pdf|document|file))?))?",
        r"what is (?:in (?:this|the|my) (?:pdf|document|file)|(?:this|the|my) (?:pdf|document|file|notes) about|in here|here|inside(?: (?:this|the) (?:pdf|document|file))?)",
        r"what does (?:this|the|my) (?:pdf|document|file|notes) (?:contain|cover|say)",
        r"(?:tell me|show me) what (?:is in|(?:this|the|my) (?:pdf|document|file) is about|(?:this|the|my) (?:pdf|document|file) contains)(?: (?:this|the|my) (?:pdf|document|file))?",
        r"(?:list|show)(?:\s+me)?\s+(?:the\s+)?(?:main\s+|key\s+)?topics(?:\s+(?:in|covered in|from)\s+(?:this|the|my)\s+(?:pdf|document|file|notes))?",
        r"(?:इसमें|इसमें\s+यहाँ|यहाँ|इस\s+(?:पीडीएफ|pdf|फ़ाइल|फाइल|दस्तावेज़|दस्तावेज)\s+में)\s+क्या\s+है",
        r"(?:इसका|इस\s+(?:पीडीएफ|pdf|फ़ाइल|फाइल|दस्तावेज़|दस्तावेज)\s+का)?\s*सारांश(?:\s+(?:दो|बताओ|बताइए|दीजिए))?",
        r"(?:isme|is mein|ismein|pdf me|pdf mein|is pdf me|is pdf mein|document me)\s+kya\s+(?:hai|h)",
        r"(?:summary|overview)\s+(?:batao|do|de do)",
    )
    return any(re.fullmatch(pattern, q, flags=re.IGNORECASE) for pattern in patterns)
