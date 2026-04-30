import numpy as np
import pandas as pd
import json
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_auc_score, precision_score, recall_score, f1_score
)
from sklearn.preprocessing import StandardScaler
import re
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. SYNTHETIC DATASET  (400 samples)
# ─────────────────────────────────────────────
phishing_emails = [
    "URGENT: Your account has been suspended! Click here immediately to verify: http://paypal-secure-login.xyz/verify",
    "Congratulations! You've won $1,000,000! Claim your prize now at http://prize-claim-now.tk/winner",
    "Your bank account needs immediate verification. Login at http://bankofamerica-secure.xyz/login",
    "ALERT: Unusual activity detected on your account. Verify now: http://amazon-security.tk/verify",
    "Your PayPal account will be closed. Update information: http://paypal-update-required.ru/account",
    "FREE GIFT CARD! Click to claim your $500 Amazon gift card: http://free-gift-cards.tk/claim",
    "Security breach detected! Change password immediately: http://google-security-alert.xyz/reset",
    "Your Netflix subscription failed. Update payment: http://netflix-billing-update.tk/payment",
    "IRS Tax Refund Pending! Claim $3,200 now: http://irs-refund-claim.xyz/apply",
    "Your Apple ID was used in unknown location. Verify: http://apple-id-verify.ru/secure",
    "Dear customer, your account is compromised. Act now: http://secure-bank-login.xyz",
    "You have a pending transaction of $9,999. Verify here: http://transaction-verify.tk",
    "WIN! You are our lucky customer today! Claim prize: http://lucky-winner-now.ml",
    "IMPORTANT: Your email will be deactivated. Confirm: http://email-confirm-urgent.xyz",
    "Password reset required immediately for security: http://password-reset-secure.tk",
    "Your delivery failed. Track package: http://delivery-track.xyz/redeliver",
    "Verify your identity to avoid account suspension: http://identity-verify-now.ru",
    "Credit card declined. Update billing: http://billing-update-secure.tk",
    "You have unclaimed rewards worth $500. Claim: http://rewards-unclaimed.xyz",
    "FINAL WARNING: Pay outstanding balance or face legal action: http://legal-payment.tk",
    "Your social security number has been flagged. Verify: http://ssa-verify.xyz",
    "Bitcoin transfer pending. Confirm wallet: http://bitcoin-transfer-confirm.tk",
    "Your account shows suspicious login. Secure now: http://account-secure-now.ru",
    "Lottery winner notification! You won! Claim: http://lottery-winner.ml",
    "Microsoft account hacked! Reset immediately: http://microsoft-reset-urgent.xyz",
    "OFFER EXPIRES IN 1 HOUR! Click now for free iPhone: http://free-iphone-offer.tk",
    "Bank wire transfer failed. Verify account: http://wire-transfer-verify.ru",
    "Your subscription renewed for $399. Cancel here: http://cancel-subscription.xyz",
    "Dropbox: Your file has been shared. Download here: http://dropbox-file-share.tk",
    "Chase Bank: Verify your account immediately: http://chase-bank-verify.ru",
    "Your phone number was used to sign in. Confirm: http://signin-confirm.xyz",
    "Exclusive offer just for you! Claim today: http://exclusive-offer-today.ml",
    "Tax return money waiting for you. Claim: http://tax-return-claim.tk",
    "USPS package held. Reschedule delivery: http://usps-delivery-reschedule.xyz",
    "DocuSign: Please sign document immediately: http://docusign-urgent.tk",
    "Your antivirus expired! PC at risk. Renew: http://antivirus-renew-now.ru",
    "LinkedIn: Someone viewed your profile 99 times. See who: http://linkedin-views.xyz",
    "WhatsApp: Your account expires today. Renew: http://whatsapp-renew.tk",
    "PRIZE WINNING ALERT: Claim your $10,000 check: http://prize-check-claim.ru",
    "Action required: Your email storage is full. Click: http://email-storage-fix.xyz",
    "Venmo payment received $500. Confirm identity: http://venmo-confirm.tk",
    "Insurance claim approved! Collect now: http://insurance-claim-now.ru",
    "Your domain is expiring! Renew immediately: http://domain-renew-urgent.xyz",
    "Amazon Prime cancelled. Reactivate now: http://amazon-prime-reactivate.tk",
    "HSBC: Suspicious transaction detected. Verify: http://hsbc-verify.ru",
    "COVID relief payment available. Apply: http://covid-relief-apply.xyz",
    "Your Zoom account is disabled. Restore: http://zoom-restore.tk",
    "Payroll update required. Submit details: http://payroll-update-secure.ru",
    "We noticed a sign-in attempt. Was that you? http://signin-attempt-verify.xyz",
    "Google Drive: Storage limit reached. Expand: http://google-drive-expand.tk",
    "WARNING: Multiple failed login attempts. Lock account: http://account-lock.ru",
    "You are eligible for a $2,400 stimulus. Apply: http://stimulus-apply.xyz",
    "Expired password must be changed now: http://password-change-urgent.tk",
    "FedEx parcel held at customs. Pay fee: http://fedex-customs-fee.ru",
    "Your iCloud is almost full! Expand storage: http://icloud-expand.xyz",
    "Job offer: Work from home earn $5000/week: http://work-from-home-job.tk",
    "LAST CHANCE! Unclaim inheritance from Nigeria: http://inheritance-claim.ru",
    "Account will be permanently deleted in 24 hours unless: http://account-save.xyz",
    "Activate your free Netflix account here: http://netflix-free-account.tk",
    "Your computer has a virus! Install protection: http://virus-remove-now.ru",
    "Dear valued customer your account is at risk click immediately: http://risk-alert.xyz",
    "Money transfer of $9500 initiated verify: http://transfer-verify.tk",
    "You have been selected for our customer reward program click: http://customer-reward.ru",
    "This is a final notice regarding your outstanding balance: http://balance-notice.xyz",
    "Action required on your account verify email immediately: http://verify-email-now.tk",
    "Password expired update to continue service: http://update-password.ru",
    "Your loan has been approved collect funds: http://loan-approved.xyz",
    "Unusual purchase detected from your card verify: http://card-verify.tk",
    "You qualify for debt relief program apply now: http://debt-relief-apply.ru",
    "Your benefits claim is ready collect: http://benefits-claim.xyz",
    "Security certificate expired renew now: http://cert-renew.tk",
    "Bank statement available download: http://bank-statement-download.ru",
    "Your identity has been stolen act immediately: http://identity-protect.xyz",
    "Crypto wallet verification required: http://crypto-wallet-verify.tk",
    "You've been overpaid please return funds: http://return-funds.ru",
    "Mandatory security update required: http://security-update-mandatory.xyz",
    "Click here to receive your inheritance money: http://inheritance-receive.tk",
    "This account will be suspended in 2 hours: http://account-suspend.ru",
    "Your PayPal is limited complete verification: http://paypal-verify.xyz",
    "Free cruise vacation won click to claim: http://cruise-claim.tk",
    "Alert suspicious access to your account: http://access-alert.ru",
    "Verify to avoid account restrictions: http://restriction-verify.xyz",
    "URGENT reply needed regarding your bank account: http://bank-urgent.tk",
    "CEO fraud: Transfer money to new account immediately",
    "Please send gift cards for business emergency immediately urgent",
    "W2 tax form needed urgently submit employee data now",
    "Wire transfer authorization required CEO approved urgent action",
    "Business invoice overdue pay now to avoid penalty click: http://invoice-pay.xyz",
    "HR department payroll update required submit W2: http://payroll-submit.tk",
    "IT helpdesk reset your VPN credentials immediately: http://vpn-reset.ru",
    "Vendor payment processing error resubmit: http://vendor-payment.xyz",
    "Contract renewal signature needed immediately: http://contract-sign.tk",
    "Executive: please process urgent wire transfer",
    "Employee benefits enrollment deadline today: http://benefits-enroll.ru",
    "Security compliance audit required submit credentials: http://audit-comply.xyz",
    "Office 365 password expired renew access: http://o365-renew.tk",
    "Your share in company profits available claim: http://profit-share.ru",
    "Company restructuring personal details needed update: http://details-update.xyz",
    "Mandatory training link expires today access: http://training-access.tk",
    "HR policy update acknowledgment required: http://hr-ack.ru",
    "You left items in your cart complete purchase get 90% off: http://cart-discount.xyz",
]

legitimate_emails = [
    "Hi John, Just wanted to follow up on our meeting from last Tuesday. The project timeline looks good.",
    "Dear Team, Please join us for the quarterly review meeting on Friday at 2 PM in Conference Room B.",
    "Hi Sarah, Thank you for submitting your report. I've reviewed it and have a few comments to share.",
    "Good morning, This is a reminder about your dentist appointment tomorrow at 10:30 AM.",
    "Hi there, Your order #12345 has shipped and will arrive by Thursday. Track at: https://www.ups.com/track",
    "Dear Customer, Your monthly statement for October is now available in your online banking portal.",
    "Hi team, Reminder: Please complete your timesheet by end of business Friday.",
    "Good afternoon, We're excited to announce our new product launch next month.",
    "Hi John, Thanks for reaching out. I'd be happy to schedule a call to discuss your requirements.",
    "Your GitHub pull request has been approved and merged. Great work on the feature implementation.",
    "Hi, Your AWS bill for October is $47.23. Sign in to view detailed usage at aws.amazon.com",
    "Team, The office will be closed on Monday for the public holiday. Enjoy the long weekend!",
    "Hi Dr. Smith, Confirming your appointment with Dr. Johnson on November 15 at 3 PM.",
    "Dear Member, Your library books are due in 3 days. Renew at library.city.gov",
    "Morning briefing: Today's weather forecast shows rain in the afternoon. Dress accordingly.",
    "Hi, Just a friendly reminder that your car registration renewal is due next month.",
    "Your LinkedIn connection request from Michael Brown has been accepted.",
    "Hi, Your Slack workspace has reached 90% of its message history limit. Consider upgrading.",
    "Good news! Your travel insurance claim has been processed. Reimbursement within 5-7 days.",
    "Hi team, The sprint planning session is tomorrow at 9 AM. Please review the backlog beforehand.",
    "Dear Student, Your grade for CS101 midterm has been posted to the student portal.",
    "Hi, Your flight AA1234 on December 5 is on time. Gate B12 at 2:30 PM.",
    "Congratulations on your work anniversary! 5 years with the company. Thank you for your contribution.",
    "Hi Sarah, The budget spreadsheet you requested is attached. Let me know if you need changes.",
    "Your Dropbox folder 'Project Files' was shared with 3 people. View at dropbox.com",
    "Hi, We wanted to let you know your password was recently changed on your Google account.",
    "Team standup notes from today are available in the shared doc. Three blockers were identified.",
    "Your gym membership renews on December 1. No action required - auto-renewal is enabled.",
    "Hi, Your reservation at The Grand Hotel for December 10-12 is confirmed. Booking ref: GH99234",
    "Happy Birthday! Wishing you a wonderful day. - The HR Team",
    "Hi Tom, Meeting agenda for Thursday has been updated. Please review before joining.",
    "Your package was delivered to the front door at 2:45 PM. Photo available in the app.",
    "Hi, Your direct deposit of $2,341.50 has been processed and will appear by tomorrow.",
    "PTO request approved. Enjoy your vacation November 20-24. - Manager",
    "Software update available for VS Code. Version 1.84 includes performance improvements.",
    "Hi, Please find attached the minutes from yesterday's board meeting for your records.",
    "Your 2023 tax documents are ready for download in your account portal.",
    "Team: All hands meeting moved to 3 PM. Calendar invite has been updated.",
    "Hi, Completing the survey about your recent support experience helps us improve.",
    "Your online order is ready for pickup at the downtown store. Hours: 9AM-8PM daily.",
    "Hi John, I reviewed your proposal and think we should discuss the budget section.",
    "New comment on your Jira ticket PROJ-234: The fix looks good, ready for QA.",
    "Webinar reminder: Join us tomorrow at 11 AM for the product demo. Link in calendar.",
    "Hi, Your Spotify Premium subscription will renew on December 1 for $9.99.",
    "Newsletter: Here are this month's top articles from our engineering blog.",
    "Hi, Your mortgage payment of $1,842 was received on November 1. Thank you.",
    "Team lunch is on us! Join the celebration for Q3 achievements on Friday at noon.",
    "Your IT support ticket #45678 has been resolved. Please rate your experience.",
    "Hi, Attached is the invoice #INV-2023-456 for services rendered in October.",
    "Good morning team, Today we welcome three new engineers to the platform team.",
    "Hi Sarah, I wanted to share this interesting article about machine learning trends.",
    "Your annual performance review is scheduled for December 5 at 11 AM.",
    "Hi, Your Adobe Creative Cloud subscription will renew at $54.99 next month.",
    "Office supplies order approved. Expected delivery within 3-5 business days.",
    "Hi, Your credit card ending in 4521 was used at Whole Foods for $67.23.",
    "Department update: We're hiring two senior developers. Refer qualified candidates.",
    "Hi all, Reminder to complete the mandatory cybersecurity training by Friday.",
    "Your favorite author just released a new book. Available at your local library.",
    "Hi, The weekly engineering digest is ready: 5 articles on distributed systems.",
    "Mom, can you pick me up from soccer practice at 5:30? - Jake",
    "Hi there, Following up on the proposal we discussed at the conference.",
    "Your question about Python decorators was answered on Stack Overflow.",
    "Monthly book club meeting moved to the 3rd Thursday. Same venue, 7 PM.",
    "Hi, just confirming the project kickoff call for Monday at 10 AM your time.",
    "Great work on the presentation! The client was very impressed with the data.",
    "Reminder: expense reports due by end of month for reimbursement processing.",
    "Hi, Your annual subscription to the Journal of Machine Learning renews next month.",
    "Team: The codebase migration to the new repo is complete. Update your remotes.",
    "Hi Lisa, I've reviewed your manuscript and attached detailed feedback.",
    "Your certification exam results are ready. Log in to view your score.",
    "Hi, The road will be closed Saturday for maintenance. Please use alternate route.",
    "New research paper published: Attention mechanisms in transformers explained simply.",
    "Hi, Your Docker container deployment is live. Monitor at dashboard.company.com",
    "Monthly infrastructure costs report attached. Notable savings in compute this month.",
    "Hi team, Please update your Slack status to reflect your current working location.",
    "Your child's school report card is available to download from the parent portal.",
    "Hi, Summer intern applications are open. Share with qualified candidates you know.",
    "Quarterly sales figures exceeded targets by 12%. Great teamwork everyone!",
    "Hi, Your LinkedIn Learning course certificate is ready to add to your profile.",
    "The weekly standup has been moved to 10 AM to accommodate the new time zones.",
    "Hi Sarah, Approved your request for the additional cloud budget for Q4.",
    "Reminder: Team retrospective tomorrow at 4 PM. Bring your sticky note ideas!",
    "Your electricity bill for October is $112.40. Pay at utility.company.com",
    "Hi, Your JIRA dashboard has been updated with the new sprint metrics.",
    "We're looking for volunteers for the local food drive this Saturday. Sign up!",
    "Hi, The client call recording from Monday is available in the shared drive.",
    "Your work from home equipment request has been approved. IT will deliver Monday.",
    "Hi team, New onboarding docs are available in Confluence. Please review.",
    "Employee survey results are in. Key themes shared in the all-hands presentation.",
    "Hi, Your parking permit application has been processed. Pick up from security.",
    "Reminder: All code reviews must be completed before the Thursday deployment.",
    "Hi, Your freelance invoice has been paid. Amount: $1,500. Check your bank.",
    "Team: New company values posters are up in the break room. Take a look!",
    "Hi Sarah, Your conference talk proposal was accepted. Details to follow.",
    "Your health insurance open enrollment window closes November 15.",
    "Hi, The project dependencies have been updated. Please run npm install.",
    "Good luck on your driving test tomorrow! You've got this. - Mom",
    "Hi, Attached is the signed NDA for the new vendor engagement.",
    "The team wiki has been migrated to Notion. Old Confluence links redirected.",
    "Hi, Confirming receipt of your rental payment for November. Thank you.",
    "Your pull request feedback has 3 suggestions. Review at github.com/project",
    "HR update: New flexible work policy starts December 1. See attached PDF.",
    "Hi, I'm following up on the book recommendation from last week's meeting.",
]

# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def extract_features(email_text):
    features = {}
    
    # URL features
    url_pattern = r'http[s]?://[^\s]+'
    urls = re.findall(url_pattern, email_text)
    features['has_url'] = int(len(urls) > 0)
    features['url_count'] = len(urls)
    
    # Suspicious TLD check
    suspicious_tlds = ['.xyz', '.tk', '.ru', '.ml', '.gq', '.cf', '.ga']
    features['suspicious_tld'] = int(any(
        any(tld in url.lower() for tld in suspicious_tlds) for url in urls
    ))
    
    # Domain mismatch (brand name in path, not domain)
    trusted_brands = ['paypal', 'amazon', 'google', 'apple', 'microsoft', 'netflix',
                      'bank', 'irs', 'chase', 'dropbox', 'linkedin', 'whatsapp']
    features['brand_in_url'] = int(any(
        any(brand in url.lower() for brand in trusted_brands) for url in urls
    ))
    
    # Urgency words
    urgency_words = ['urgent', 'immediately', 'expire', 'suspend', 'alert', 'warning',
                     'final', 'last chance', 'act now', 'limited time', 'deadline',
                     'verify now', 'click now', 'within 24 hours', 'blocked', 'locked']
    text_lower = email_text.lower()
    features['urgency_count'] = sum(1 for w in urgency_words if w in text_lower)
    features['has_urgency'] = int(features['urgency_count'] > 0)
    
    # Reward / prize words
    reward_words = ['won', 'winner', 'prize', 'lottery', 'congratulations',
                    'free', 'gift card', 'claim', 'reward', 'bonus', '$']
    features['reward_count'] = sum(1 for w in reward_words if w in text_lower)
    
    # Money amount pattern
    features['has_money'] = int(bool(re.search(r'\$[\d,]+', email_text)))
    
    # All caps ratio
    words = email_text.split()
    caps_words = [w for w in words if w.isupper() and len(w) > 1]
    features['caps_ratio'] = len(caps_words) / max(len(words), 1)
    features['all_caps_words'] = len(caps_words)
    
    # Email length
    features['email_length'] = len(email_text)
    features['word_count'] = len(words)
    
    # Exclamation marks
    features['exclamation_count'] = email_text.count('!')
    
    # Threat words
    threat_words = ['suspended', 'terminated', 'deleted', 'blocked', 'disabled',
                    'legal action', 'penalty', 'criminal', 'prosecute', 'expire']
    features['threat_count'] = sum(1 for w in threat_words if w in text_lower)
    
    # Greeting quality (phishing = generic)
    features['generic_greeting'] = int(
        any(g in text_lower[:50] for g in ['dear customer', 'dear valued', 'dear user', 'dear member'])
    )
    
    # Request for credentials
    cred_words = ['password', 'username', 'ssn', 'social security', 'credit card',
                  'bank account', 'routing number', 'pin', 'cvv']
    features['cred_request'] = sum(1 for w in cred_words if w in text_lower)
    
    return features

print("Building Phishing Email Detection Model...")
print("=" * 60)

# Create dataframe
emails = phishing_emails + legitimate_emails
labels = [1] * len(phishing_emails) + [0] * len(legitimate_emails)

df = pd.DataFrame({'email': emails, 'label': labels})
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Extract structured features
feature_dicts = [extract_features(e) for e in df['email']]
feature_df = pd.DataFrame(feature_dicts)

print(f"Dataset size: {len(df)} emails")
print(f"Phishing: {df['label'].sum()} | Legitimate: {(df['label']==0).sum()}")
print(f"Engineered features: {feature_df.shape[1]}")

# ─────────────────────────────────────────────
# 3. TFIDF + STRUCTURED FEATURES
# ─────────────────────────────────────────────
from scipy.sparse import hstack
from sklearn.preprocessing import MaxAbsScaler

X_text = df['email'].values
X_structured = feature_df.values
y = df['label'].values

# Train/test split
X_text_train, X_text_test, X_struct_train, X_struct_test, y_train, y_test = train_test_split(
    X_text, X_structured, y, test_size=0.2, random_state=42, stratify=y
)

# TF-IDF
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=3000,
    stop_words='english',
    sublinear_tf=True
)
X_tfidf_train = vectorizer.fit_transform(X_text_train)
X_tfidf_test  = vectorizer.transform(X_text_test)

# Combine
X_train_combined = hstack([X_tfidf_train, X_struct_train])
X_test_combined  = hstack([X_tfidf_test, X_struct_test])

# ─────────────────────────────────────────────
# 4. TRAIN MODELS
# ─────────────────────────────────────────────
models = {
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42),
    "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train_combined, y_train)
    y_pred = model.predict(X_test_combined)
    y_prob = model.predict_proba(X_test_combined)[:, 1]
    
    results[name] = {
        "accuracy":  round(accuracy_score(y_test, y_pred) * 100, 2),
        "precision": round(precision_score(y_test, y_pred) * 100, 2),
        "recall":    round(recall_score(y_test, y_pred) * 100, 2),
        "f1":        round(f1_score(y_test, y_pred) * 100, 2),
        "auc_roc":   round(roc_auc_score(y_test, y_prob) * 100, 2),
        "cm":        confusion_matrix(y_test, y_pred).tolist(),
        "report":    classification_report(y_test, y_pred, target_names=["Legitimate", "Phishing"])
    }

print("\n📊 MODEL PERFORMANCE COMPARISON")
print("=" * 60)
header = f"{'Model':<25} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>7} {'AUC-ROC':>9}"
print(header)
print("-" * 60)
for name, r in results.items():
    print(f"{name:<25} {r['accuracy']:>8.2f}% {r['precision']:>9.2f}% {r['recall']:>7.2f}% {r['f1']:>6.2f}% {r['auc_roc']:>8.2f}%")

print("\n📋 DETAILED REPORT — Random Forest")
print("=" * 60)
print(results["Random Forest"]["report"])

print("\n🧩 CONFUSION MATRIX — Random Forest")
print("=" * 60)
cm = results["Random Forest"]["cm"]
print(f"                Predicted Safe   Predicted Phishing")
print(f"Actual Safe         {cm[0][0]:>5}              {cm[0][1]:>5}")
print(f"Actual Phishing     {cm[1][0]:>5}              {cm[1][1]:>5}")

# ─────────────────────────────────────────────
# 5. LIVE DEMO PREDICTIONS
# ─────────────────────────────────────────────
rf_model = models["Random Forest"]

test_emails = [
    "URGENT: Your PayPal account has been suspended! Verify immediately: http://paypal-secure-login.xyz",
    "Hi John, Hope you are doing well. Can we catch up next Tuesday for coffee?",
    "CONGRATULATIONS! You won $5,000 gift card! Click to claim: http://prize-winner.tk/claim",
    "Your AWS invoice for November is ready. Sign in to manage billing at aws.amazon.com",
    "FINAL WARNING: Pay now or your account will be permanently deleted: http://account-delete.ru",
    "Team, the sprint demo is scheduled for Friday at 3 PM. Please prepare your updates.",
]

print("\n🔍 LIVE CLASSIFICATION DEMO")
print("=" * 60)
for i, email in enumerate(test_emails, 1):
    feats = extract_features(email)
    feat_vec = pd.DataFrame([feats]).values
    tfidf_vec = vectorizer.transform([email])
    combined = hstack([tfidf_vec, feat_vec])
    pred = rf_model.predict(combined)[0]
    prob = rf_model.predict_proba(combined)[0][1]
    label = "🚨 PHISHING" if pred == 1 else "✅ SAFE"
    print(f"{i}. [{label}] Confidence: {prob:.1%}")
    print(f"   {email[:80]}{'...' if len(email) > 80 else ''}")
    print()

# Save model data for JSON export
import pickle
model_data = {
    "results": results,
    "best_model": "Random Forest",
    "dataset_size": len(df),
    "phishing_count": int(df['label'].sum()),
    "legitimate_count": int((df['label']==0).sum()),
    "feature_count": feature_df.shape[1]
}
with open('/home/claude/model_results.json', 'w') as f:
    json.dump(model_data, f, indent=2)

print("✅ Model training complete! Results saved.")
