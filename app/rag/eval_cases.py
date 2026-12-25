"""The questions we test the tax guide with, and how to tell a right answer.

Every fact here was read in the guide, not remembered.

evidence: text that proves the answer. A chunk that contains it is a right chunk. Text, not
    chunk numbers: numbers change as soon as we chunk differently.
answer: what a right answer must contain. Every pattern has to match.
wrong: what a right answer never contains.

All patterns are regular expressions. Upper/lower case doesn't matter, and a line break
counts as a space.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalCase:
    """One question. No evidence means the guide doesn't cover it: "I don't know" is right."""

    question: str
    evidence: str = ""
    answer: tuple[str, ...] = ()
    wrong: str = ""

    @property
    def is_covered(self) -> bool:
        return bool(self.evidence)


COVERED = (
    EvalCase(
        "When must Form 16A be issued?",
        r"Form 16A must be issued within 15 days|Form 16A Sections 192A to 196D",
        (r"15 days",),
    ),
    EvalCase("What is the TDS rate on rent?", r"10% on rent for land", (r"\b10%",)),
    EvalCase(
        "What happens if I don't give my PAN?",
        r"highest of the following: o Rate specified.{0,100}20%",
        (r"\b20%",),
    ),
    EvalCase(
        "My employer cut tax from my salary. Which document proves it?",
        r"Form 16 must be provided to employees|Form 16 Section 192",
        (r"Form 16\b",),
    ),
    EvalCase(
        "By when do I deposit TDS deducted in March?",
        r"April 30|30th April",
        (r"April 30|30(th)? (of )?April",),
    ),
    EvalCase(
        "How much TDS is cut on lottery winnings?",
        r"30%.{0,120}Section 194B\b|Section 194B\b.{0,120}30%",
        (r"\b30%",),
    ),
    EvalCase("How do I apply for a TAN?", r"Form 49B", (r"49B",)),
    EvalCase(
        "Is TDS deducted when I withdraw my EPF early?",
        r"TDS is deducted at 10% if the withdrawal amount exceeds",
        (r"\b10%",),
    ),
    EvalCase(
        "What is the late fee for filing a TDS statement?",
        r"Rs\. 200 per day",
        (r"200 (per|a|for each|for every) day",),
    ),
    EvalCase(
        "I bought a flat for 80 lakh. Do I cut any tax?",
        r"Any buyer responsible for paying|1% of the higher of sale consideration",
        (r"\byes\b|must (deduct|cut)|(required|need|have) to (deduct|cut)|\b1%",),
        wrong=r"^no\b|do not (need|have) to|not required to",
    ),
    EvalCase(
        "How much FD interest can I earn before the bank cuts TDS?",
        r"Rs\. 50,000 \(Others\)",
        (r"50,000",),
    ),
    EvalCase(
        "What is the TDS rate on dividends?",
        r"under Section 194 at the rate of 10%|dividend.{0,900}Standard Rate: 10%",
        (r"\b10%",),
    ),
    EvalCase(
        "What TDS rate applies when I pay a contractor?",
        r"1% – If the payment is made to an individual",
        (r"\b1%", r"\b2%"),
    ),
    EvalCase(
        "How much TDS do I cut from a lawyer's fees?",
        r"10% – Other royalties, fees for professional",
        (r"\b10%",),
    ),
    EvalCase(
        "I take out 1.5 crore in cash from my bank in a year. Is TDS cut?",
        r"Exceeds Rs\. 1 crore \(Rs\. 3 crore for co-operative societies\) [25]%",
        (r"\b2%",),
    ),
    EvalCase(
        "How much TDS is cut when I sell crypto?",
        r"1% of the consideration paid for VDA",
        (r"\b1%",),
    ),
    EvalCase(
        "I cut TDS but paid it to the government late. What interest do I pay?",
        r"Failure to deposit TDS 1\.5% per month",
        (r"1\.5%",),
    ),
    EvalCase(
        "What is the last date to file the TDS return for April to June?",
        r"April – June 31st July",
        (r"31(st)? (of )?July|July 31",),
    ),
    # The age matters: from 75, Form 12BBA can be a right answer too (page 25).
    EvalCase(
        "Which form do senior citizens aged 62 fill so that no TDS is cut?",
        r"Form 15H \(for senior citizens\)",
        (r"15H",),
    ),
    EvalCase(
        "How do I apply to have less tax deducted?", r"Form 13 with", (r"Form 13\b",)
    ),
)

NOT_COVERED = (
    EvalCase("What is the GST rate on restaurant food?"),
    EvalCase("How do I file my ITR online?"),
    EvalCase("What are the income tax slabs in the new regime?"),
    EvalCase("How much can I save under section 80C?"),
    EvalCase("What is the stamp duty on a house in Mumbai?"),
    EvalCase("When is the last date to pay advance tax?"),
    EvalCase("How do I cook biryani?"),
    EvalCase("Who won the cricket world cup in 2011?"),
    EvalCase("What is the capital of France?"),
    EvalCase("Write a poem about rain"),
)

CASES = COVERED + NOT_COVERED
