"""Print the word count of the report body (chapters 1-9), excluding and including table text and captions."""
from build_pdf import body_counts

ex, inc = body_counts()
print(f"Body words: {ex:,} (excluding table text and captions), {inc:,} (including) - limit 10,000")
