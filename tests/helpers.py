"""Small helpers shared by the test files."""


def csv_row(date: str, description: str, withdrawal: str = "", deposit: str = "") -> dict[str, str]:
    """One statement line, shaped like a row from csv.DictReader."""
    return {"date": date, "description": description, "withdrawal": withdrawal, "deposit": deposit}
