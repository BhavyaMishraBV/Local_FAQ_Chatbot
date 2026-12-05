# Template for your own FAQ answers. Copy this file to faq_dict.py and fill it in with your local required data.
# chatbot.py loads faq_dict.py when it exists (keep it private, see .gitignore),
# otherwise it falls back to this empty template and relies on the model alone.
#
# How to collect questions and answers:
#   1. List the questions your customers or students really ask (email, chat logs,
#      support tickets, front-desk notes). Aim for 50-100 to start.
#   2. Write one short, factual sentence per answer. The model is trained on
#      one-sentence answers, so one-sentence answers are what it will produce.
#   3. Add a few wording variants of your most common questions.
#   4. Keep the same pairs (plus a held-out set) in data/train_faq.xlsx and
#      data/test_faq.xlsx with the columns Question and Answer.
#
# Keys are matched fuzzily against what the user types, in lowercase. Example:
#   "what are your opening hours": "We are open Monday to Friday, 9 AM to 5 PM.",

faq_dict = {
}
