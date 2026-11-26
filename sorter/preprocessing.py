"""Text cleaning shared by training, evaluation and the web app.

Only the issue title and body ever reach the model. The rules below were
written after reading real microsoft/vscode issues of all three categories;
each rule removes text that comes from an issue template or from the
built-in issue reporter instead of from the person describing the problem.
"""
import re
import unicodedata

# Longest body we look at. Very long issues are mostly pasted logs; the first
# 20,000 characters carry the description.
MAX_BODY_CHARS = 20_000

# "[Bug] ...", "Feature request: ...", "(Question) ..." would hand the answer
# to the model, so these prefixes are removed from titles.
TITLE_PREFIX = re.compile(
    r"^\s*(?:[\[(]\s*(?:bug(?:\s*report)?|feature(?:\s*request)?|feat|question|request)\s*[\])]"
    r"|(?:bug(?:\s*report)?|feature\s*request|feature|question)\s*:)\s*",
    re.IGNORECASE,
)

# HTML comments hold template instructions. The VS Code templates also hide
# markers such as "Do Not Delete This! feature_request_template" in them,
# which name the category directly.
HTML_COMMENT = re.compile(r"<!--.*?(?:-->|$)", re.DOTALL)

# The issue reporter appends <details> blocks with system info, installed
# extensions and A/B experiment flags. They describe the machine, not the issue.
DETAILS_BLOCK = re.compile(r"<details>.*?(?:</details>|$)", re.DOTALL | re.IGNORECASE)

# Lines produced by a template or by the issue reporter. "Issue Type: <b>Bug</b>"
# is written by the reporter and is often wrong (many "*question" issues
# arrive as "Bug"), but in either case it is a leaked form field.
TEMPLATE_LINE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:"
    r"(?:issue\s+)?type:\s*(?:<b>)?\s*(?:bug|feature request|performance issue|question)\b.*"
    r"|vs ?code version:.*"
    r"|os version:.*"
    r"|remote os version:.*"
    r"|modes:.*"
    r"|sandboxed:.*"
    r"|restricted mode:.*"
    r"|does this issue occur when all extensions are disabled\?.*"
    r"|steps to reproduce:\s*"
    r"|\(\d+ theme extensions? excluded\)"
    r"|extensions?: none"
    # Footer of the web issue reporter (vscode.dev / Codespaces). It is far
    # more common on "*question" issues, so leaving it in would let the model
    # learn "browser user agent => Question" instead of reading the text.
    r"|(?:user )?agent:.*"
    r"|embedder:.*"
    # Block copied from Help > About (version, commit, Electron, ...).
    r"|(?:version|commit|date|electron|electronbuildid|chromium|node\.js|v8|os):.*"
    # Placeholder the reporter inserts when the description is left empty.
    r"|add issue description here"
    r")$",
    re.IGNORECASE | re.MULTILINE,
)

MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
MARKDOWN_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
URL = re.compile(r"https?://\S+")
HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
# Markdown markup characters carry no meaning for a bag-of-words model.
MARKUP = re.compile(r"[`*#>|_~]+|^\s*[-=]{3,}\s*$", re.MULTILINE)


def clean_title(title):
    title = unicodedata.normalize("NFKC", title or "")
    return TITLE_PREFIX.sub("", title).strip()


def clean_body(body):
    text = unicodedata.normalize("NFKC", body or "")[:MAX_BODY_CHARS]
    # GitHub bodies use Windows line endings; line-based rules need plain "\n".
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = HTML_COMMENT.sub(" ", text)
    text = DETAILS_BLOCK.sub(" ", text)
    text = TEMPLATE_LINE.sub(" ", text)
    text = MARKDOWN_IMAGE.sub(" ", text)
    text = MARKDOWN_LINK.sub(r"\1", text)
    # URLs are mostly screenshots, gists and links to other issues. Their
    # random path segments would only add noise tokens.
    text = URL.sub(" ", text)
    # Keep the words inside tags such as <kbd>Ctrl</kbd>, drop the tags.
    text = HTML_TAG.sub(" ", text)
    # Code blocks and stack traces are kept: an error message is a real
    # signal that someone reports a bug, not a template artefact.
    text = MARKUP.sub(" ", text)
    return " ".join(text.split())


def clean_issue_text(title, body=""):
    """Return the single string the vectorizer sees for one issue."""
    return " ".join(part for part in (clean_title(title), clean_body(body)) if part)
