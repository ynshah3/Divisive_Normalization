"""
Optional e-mail notification of training results (config key: email_result).

Credentials are read from environment variables so that none are stored in the code:
    DIVNORM_EMAIL_SENDER    sender gmail address
    DIVNORM_EMAIL_PASSWORD  app password for the sender account
"""
import os
import smtplib
from email.mime.text import MIMEText

def send_emails(subject, body, recipents, sender=None, password=None):
    sender = sender or os.environ.get('DIVNORM_EMAIL_SENDER')
    password = password or os.environ.get('DIVNORM_EMAIL_PASSWORD')
    if not sender or not password or not recipents:
        print("Email not sent: set DIVNORM_EMAIL_SENDER / DIVNORM_EMAIL_PASSWORD and email_recipents in the config.")
        return
    msg = MIMEText(body)
    msg['Subject'] = subject
    msg['From'] = sender
    msg['To'] = ', '.join(recipents)
    with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp_server:
        smtp_server.login(sender, password)
        smtp_server.sendmail(sender, recipents, msg.as_string())

def format_result(train_loss, train_acc, val_loss, val_acc, runtime) -> str:

    run_time_in_hour = round(runtime / 3600, 2)
    body = ''

    body += ("Best Validation Accuracy: " + str(round(max(val_acc), 2)) + "\n")
    body += ("Experiment Run Time(hrs): " + str(run_time_in_hour))
    body += "\n\n\n\n\n"

    body += ("Train Loss: " + str(train_loss) + "\n\n")
    body += ("Train Accuracy: " + str(train_acc) + "\n\n")
    body += ("Validation Loss: " + str(val_loss) + "\n\n")
    body += ("Validation Accuracy: " + str(val_acc) + "\n\n")

    return body
