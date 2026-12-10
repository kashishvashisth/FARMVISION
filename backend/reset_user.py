import pandas as pd
from werkzeug.security import generate_password_hash
from getpass import getpass
import os

file = "users.csv"

email = input("Enter your email: ").strip().lower()
password = getpass("Create a new app password: ")

if not email or not password:
    print("Email and password cannot be empty.")
    raise SystemExit

users = pd.read_csv(file)

users["username"] = users["username"].astype(str).str.strip().str.lower()

password_hash = generate_password_hash(
    password,
    method="pbkdf2:sha256"
)

if email in users["username"].values:
    users.loc[users["username"] == email, "password"] = password_hash
else:
    users.loc[len(users)] = [email, password_hash]

users.to_csv(file, index=False)

print("Account created/reset successfully!")
