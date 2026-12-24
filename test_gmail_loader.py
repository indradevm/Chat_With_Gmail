from embedchain.loaders.gmail import GmailReader

reader = GmailReader(
    query="in:inbox",
    results_per_page=5,
)

emails = reader.load_emails()

print("Number of emails returned:", len(emails))

for index, email in enumerate(emails[:3], start=1):
    print(f"\nEmail {index}:")
    print(email)