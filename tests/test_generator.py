from app.transactions.generator import generate


def test_same_seed_gives_the_same_transactions():
    assert generate(seed=7) == generate(seed=7)


def test_every_row_is_either_a_withdrawal_or_a_deposit():
    rows = generate(seed=7)

    assert rows
    assert all((row.withdrawal is None) != (row.deposit is None) for row in rows)


def test_salary_arrives_once_a_month():
    rows = generate(seed=7, months=6)

    salaries = [row for row in rows if "SALARY" in row.description]

    assert len(salaries) == 6
    assert all(row.deposit for row in salaries)


def test_rows_are_in_date_order():
    rows = generate(seed=7)

    dates = [row.txn_date for row in rows]

    assert dates == sorted(dates)
