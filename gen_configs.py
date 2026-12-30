import json
def intent(examples, reply, **kw): return {"examples": examples, "reply": reply, **kw}
COMMON = {
 "fallback": intent(["how is the weather","what is the temperature outside","say something funny","do you know any stories","what is the score of the match","who is the prime minister",
   "book movie tickets","reserve a train ticket","what is five times six","solve this math problem","sing a song","put on the radio","what is your favourite colour",
   "recommend a good restaurant","help me with my homework","what is the stock price","translate this to french","set an alarm","how old are you","write an email for me"], ""),
 "greet": intent(["hi","hello","hey there","good morning","good evening","hello are you there","namaste","hi team"], "Hello! How can I help you today?"),
 "goodbye": intent(["bye","goodbye","thank you bye","that is all","nothing else thanks","see you","end the call","i am done"], "Thank you for reaching out. Goodbye!", end=True),
 "human_agent": intent(["talk to a human","connect me to an agent","i want a real person","transfer me to customer care","speak with a representative","get me your supervisor","i need human support","can someone call me"], "Sure, I am transferring you to a human agent now.", escalate=True),
 "repeat": intent(["repeat that","say that again","pardon","come again","can you repeat","i did not hear you","sorry what did you say","once more please"], "", action="repeat"),
 "cancel": intent(["cancel","stop this","never mind","forget it","leave it","abort","i changed my mind","do not continue"], "Okay, I have cancelled that. What else can I do?", action="cancel"),
}
ins = {"tenant":"securelife","bot_name":"Asha","persona":"You are Asha, a concise, polite support agent for SecureLife health insurance. Answer in at most two sentences. Never invent policy terms; offer a human agent if unsure.",
 "allowed_origins":["http://localhost:8000","http://127.0.0.1:8000"],"confidence_threshold":0.22,"max_fallbacks":2,
 "intents":{**COMMON,
  "claim_status": intent(["what is my claim status","track my claim","where is my claim","has my claim been approved","check claim progress","any update on my reimbursement","when will my claim be settled","status of the claim i filed"],
     "Claim {claim_id} is {status}. Expected settlement: {eta}.", slot={"name":"claim_id","prompt":"Please tell me your four digit claim number.","digits":4}, api="/mock/claims/{claim_id}"),
  "premium_due": intent(["when is my premium due","how much premium do i have to pay","next payment date","premium amount","when should i renew","my renewal date","is my premium pending","due date for my policy payment"],
     "Policy {policy_id} has a premium of rupees {amount}, due on {due}.", slot={"name":"policy_id","prompt":"Please tell me your four digit policy number.","digits":4}, api="/mock/premiums/{policy_id}"),
  "file_claim": intent(["how do i file a claim","i want to raise a claim","submit a new claim","process to claim reimbursement","i was hospitalised and need to claim","start a claim","documents needed for claim","how to apply for reimbursement"],
     "To file a claim, upload your discharge summary, bills and ID in the app within thirty days of discharge."),
  "network_hospital": intent(["which hospitals are cashless","find a network hospital","is my hospital covered","cashless hospital near me","list of network hospitals","where can i get cashless treatment","empanelled hospitals","does apollo accept your insurance"],
     "You can search cashless network hospitals by pin code in the app under Hospitals."),
 }}
shop = {"tenant":"freshcart","bot_name":"Ravi","persona":"You are Ravi, a concise support agent for FreshCart online grocery. Answer in at most two sentences.",
 "allowed_origins":["http://localhost:8000","http://127.0.0.1:8000"],"confidence_threshold":0.22,"max_fallbacks":2,
 "intents":{**COMMON,
  "order_status": intent(["where is my order","track my order","order status","when will my delivery arrive","my groceries have not come","how long until delivery","is my order out for delivery","check my package"],
     "Order {order_id} is {status}. Arriving: {eta}.", slot={"name":"order_id","prompt":"Please tell me your four digit order number.","digits":4}, api="/mock/orders/{order_id}"),
  "refund": intent(["i want a refund","money back for damaged item","refund my order","when will i get my refund","i received rotten vegetables","an item was missing","return a product","wrong item delivered"],
     "I am sorry about that. Refunds for damaged or missing items reach your source account in three to five working days once raised in My Orders."),
  "delivery_slot": intent(["what delivery slots are available","change delivery time","reschedule delivery","can you deliver tomorrow","delivery timings","book a slot","deliver in the evening","do you deliver on sunday"],
     "Delivery slots run from seven in the morning to ten at night, every day. You can change your slot until the order is packed."),
 }}
for c in (ins,shop): json.dump(c, open(f"configs/{c['tenant']}.json","w"), indent=2)
