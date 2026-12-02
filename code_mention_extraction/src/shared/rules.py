# Java SE 25 JLS §3.9 distinguishes reserved from contextual keywords. Only
# reserved keywords are rejected globally; contextual keywords remain valid
# identifiers outside their grammar-specific contexts.
# https://docs.oracle.com/javase/specs/jls/se25/html/jls-3.html#jls-3.9
JAVA_RESERVED_KEYWORDS = frozenset({
    "abstract",
    "assert",
    "boolean",
    "break",
    "byte",
    "case",
    "catch",
    "char",
    "class",
    "const",
    "continue",
    "default",
    "do",
    "double",
    "else",
    "enum",
    "extends",
    "final",
    "finally",
    "float",
    "for",
    "goto",
    "if",
    "implements",
    "import",
    "instanceof",
    "int",
    "interface",
    "long",
    "native",
    "new",
    "package",
    "private",
    "protected",
    "public",
    "return",
    "short",
    "static",
    "strictfp",
    "super",
    "switch",
    "synchronized",
    "this",
    "throw",
    "throws",
    "transient",
    "try",
    "void",
    "volatile",
    "while",
    "_",
})

# JLS §§3.10.3 and 3.10.8 define these literals, which are not identifiers.
JAVA_NON_IDENTIFIER_TOKENS = JAVA_RESERVED_KEYWORDS | frozenset({"true", "false", "null"})

SUPPORTED_CODE_LANGUAGES = frozenset({"java", "python"})

TREE_SITTER_MODULE_NAMES = {
    "java": "tree_sitter_java",
    "python": "tree_sitter_python",
}
