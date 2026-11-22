"""Small curated skills taxonomy used for filters, ranking features and skill-gap analysis.

Each entry: canonical -> (case-insensitive alias regexes, optional case-sensitive regex).
Short/ambiguous tokens (Go, R, C, ML, JS) are matched case-sensitively only, to avoid false positives.
"""
import re

_S: dict[str, tuple[list[str], str | None]] = {
    # languages
    "python": (["python"], None), "java": (["java"], None),
    "javascript": (["javascript", "ecmascript"], r"\bJS\b"), "typescript": (["typescript"], r"\bTS\b"),
    "go": (["golang"], r"\bGo\b(?!-)"), "rust": ([], r"\bRust\b"), "c++": (["c\\+\\+", "cpp"], None),
    "c#": (["c#", "csharp"], None), "c": ([], r"(?<![\w-])C(?![\w+#-])(?=[\s,/)])"),
    "kotlin": (["kotlin"], None), "swift": ([], r"\bSwift\b"), "scala": (["scala"], None),
    "ruby": (["ruby"], None), "php": (["php"], None), "r": ([], r"(?<![\w-])R(?![\w-])(?=[\s,/)])"),
    "sql": (["sql"], None), "bash": (["bash", "shell scripting"], None),
    # backend
    "fastapi": (["fastapi"], None), "django": (["django"], None), "flask": (["flask"], None),
    "spring": (["spring boot"], r"\bSpring\b"), "node.js": (["node\\.?js"], None),
    "express": (["express\\.js"], None), "rails": (["ruby on rails"], None), ".net": (["\\.net", "dotnet"], None),
    "graphql": (["graphql"], None), "grpc": (["grpc"], None), "rest api": (["restful"], r"\bREST\b"),
    "microservices": (["microservices?"], None), "distributed systems": (["distributed systems?"], None),
    # frontend / mobile
    "react": (["react(?:\\.?js)?"], None), "next.js": (["next\\.?js"], None), "vue": (["vue(?:\\.?js)?"], None),
    "angular": (["angular"], None), "html": (["html5?"], None), "css": (["css3?"], None),
    "tailwind": (["tailwind"], None), "react native": (["react native"], None), "flutter": (["flutter"], None),
    "android": (["android"], None), "ios": ([], r"\biOS\b"),
    # data stores
    "postgresql": (["postgres(?:ql)?"], None), "mysql": (["mysql"], None), "mongodb": (["mongo(?:db)?"], None),
    "redis": (["redis"], None), "elasticsearch": (["elasticsearch", "opensearch"], None),
    "cassandra": (["cassandra"], None), "dynamodb": (["dynamodb"], None), "snowflake": (["snowflake"], None),
    "bigquery": (["bigquery"], None), "clickhouse": (["clickhouse"], None),
    "vector databases": (["vector databases?", "pgvector", "pinecone", "weaviate", "qdrant", "milvus"], None),
    # data / infra
    "kafka": (["kafka"], None), "spark": (["spark", "pyspark"], None), "airflow": (["airflow"], None),
    "dbt": (["dbt"], None), "etl": (["etl", "elt"], None), "aws": (["aws", "amazon web services"], None),
    "gcp": (["gcp", "google cloud"], None), "azure": (["azure"], None), "docker": (["docker"], None),
    "kubernetes": (["kubernetes", "k8s"], None), "terraform": (["terraform"], None),
    "ci/cd": (["ci/cd", "github actions", "jenkins"], None), "linux": (["linux"], None), "git": ([], r"\bGit\b"),
    "observability": (["observability", "prometheus", "grafana", "opentelemetry"], None),
    # ML / AI
    "machine learning": (["machine learning"], r"\bML\b"), "deep learning": (["deep learning"], None),
    "pytorch": (["pytorch"], None), "tensorflow": (["tensorflow"], None),
    "scikit-learn": (["scikit-learn", "sklearn"], None), "pandas": (["pandas"], None), "numpy": (["numpy"], None),
    "nlp": (["nlp", "natural language processing"], None), "computer vision": (["computer vision", "opencv"], None),
    "llm": (["llms?", "large language models?", "generative ai", "genai"], None),
    "rag": (["retrieval[- ]augmented generation"], r"\bRAG\b"), "langchain": (["langchain", "llamaindex"], None),
    "embeddings": (["embeddings?", "semantic search", "vector search"], None),
    "recommender systems": (["recommend(?:er|ation) systems?"], None),
    "information retrieval": (["information retrieval", "search ranking"], None),
    "mlops": (["mlops"], None), "statistics": (["statistics", "statistical"], None),
    "a/b testing": (["a/b test(?:ing|s)?"], None),
    "gradient boosting": (["xgboost", "lightgbm"], None), "huggingface": (["hugging ?face"], None),
    # analytics / product
    "excel": ([], r"\bExcel\b"), "tableau": (["tableau"], None), "power bi": (["power ?bi"], None),
    "figma": (["figma"], None), "data analysis": (["data analysis", "data analytics"], None),
}


def _compile() -> list[tuple[str, re.Pattern]]:
    out = []
    for canon, (aliases, cs) in _S.items():
        parts = []
        if aliases:
            parts.append(r"(?i:(?<![\w])(?:" + "|".join(aliases) + r")(?![\w]))")
        if cs:
            parts.append(cs)
        out.append((canon, re.compile("|".join(parts))))
    return out


_PATTERNS = _compile()
SKILL_NAMES = sorted(_S)


def extract_skills(text: str) -> list[str]:
    if not text:
        return []
    return sorted({canon for canon, pat in _PATTERNS if pat.search(text)})
