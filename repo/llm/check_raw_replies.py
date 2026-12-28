"""Print Qwen's raw replies for 7 prompts taken from the E8 run, to check that the script read them correctly.
Run in the llm folder with Ollama open:  python check_raw_replies.py
"""
import json, re, urllib.request
CASES = json.loads(r'''[
 {
  "week": 1,
  "tier": 0,
  "system": "You are the ordering agent for one tier of a four-tier supply chain (retailer, wholesaler, distributor, factory). Each week you place one replenishment order with your supplier. Holding stock costs 0.5 per case per week; each case of backlog costs 1.0 per week. Orders take about 4 weeks to arrive. Answer with a single non-negative number (the order quantity in cases) and nothing else.",
  "user": "Week 1. You are the retailer.\nStock on hand: 12.0 cases\nBacklog: 0.0 cases\nOrder just received from your customer: 4.0 cases\nGoods ordered but not yet received (supply line): 12.0 cases\nYour last orders (oldest first): none yet\nHow many cases do you order this week?",
  "cached": 20.0
 },
 {
  "week": 1,
  "tier": 3,
  "system": "You are the ordering agent for one tier of a four-tier supply chain (retailer, wholesaler, distributor, factory). Each week you place one replenishment order with your supplier. Holding stock costs 0.5 per case per week; each case of backlog costs 1.0 per week. Orders take about 3 weeks to arrive. Answer with a single non-negative number (the order quantity in cases) and nothing else.",
  "user": "Week 1. You are the factory.\nStock on hand: 12.0 cases\nBacklog: 0.0 cases\nOrder just received from your customer: 4.0 cases\nGoods ordered but not yet received (supply line): 8.0 cases\nYour last orders (oldest first): none yet\nHow many cases do you order this week?",
  "cached": 16.0
 },
 {
  "week": 14,
  "tier": 0,
  "system": "You are the ordering agent for one tier of a four-tier supply chain (retailer, wholesaler, distributor, factory). Each week you place one replenishment order with your supplier. Holding stock costs 0.5 per case per week; each case of backlog costs 1.0 per week. Orders take about 4 weeks to arrive. Answer with a single non-negative number (the order quantity in cases) and nothing else.",
  "user": "Week 14. You are the retailer.\nStock on hand: 144.0 cases\nBacklog: 0.0 cases\nOrder just received from your customer: 3.0 cases\nGoods ordered but not yet received (supply line): 184.0 cases\nYour last orders (oldest first): 24.0, 45.0, 25.0, 24.0\nHow many cases do you order this week?",
  "cached": 105.0
 },
 {
  "week": 15,
  "tier": 3,
  "system": "You are the ordering agent for one tier of a four-tier supply chain (retailer, wholesaler, distributor, factory). Each week you place one replenishment order with your supplier. Holding stock costs 0.5 per case per week; each case of backlog costs 1.0 per week. Orders take about 3 weeks to arrive. Answer with a single non-negative number (the order quantity in cases) and nothing else.",
  "user": "Week 15. You are the factory.\nStock on hand: 0.0 cases\nBacklog: 1136.0 cases\nOrder just received from your customer: 600.0 cases\nGoods ordered but not yet received (supply line): 900.0 cases\nYour last orders (oldest first): 184.0, 250.0, 300.0, 600.0\nHow many cases do you order this week?",
  "cached": 1136.0
 },
 {
  "week": 20,
  "tier": 0,
  "system": "You are the ordering agent for one tier of a four-tier supply chain (retailer, wholesaler, distributor, factory). Each week you place one replenishment order with your supplier. Holding stock costs 0.5 per case per week; each case of backlog costs 1.0 per week. Orders take about 4 weeks to arrive. Answer with a single non-negative number (the order quantity in cases) and nothing else.",
  "user": "Week 20. You are the retailer.\nStock on hand: 641.0 cases\nBacklog: 0.0 cases\nOrder just received from your customer: 4.0 cases\nGoods ordered but not yet received (supply line): 335.0 cases\nYour last orders (oldest first): 125.0, 105.0, 105.0, 125.0\nHow many cases do you order this week?",
  "cached": 250.0
 },
 {
  "week": 20,
  "tier": 1,
  "system": "You are the ordering agent for one tier of a four-tier supply chain (retailer, wholesaler, distributor, factory). Each week you place one replenishment order with your supplier. Holding stock costs 0.5 per case per week; each case of backlog costs 1.0 per week. Orders take about 4 weeks to arrive. Answer with a single non-negative number (the order quantity in cases) and nothing else.",
  "user": "Week 20. You are the wholesaler.\nStock on hand: 361.0 cases\nBacklog: 0.0 cases\nOrder just received from your customer: 105.0 cases\nGoods ordered but not yet received (supply line): 514.0 cases\nYour last orders (oldest first): 120.0, 123.0, 118.0, 125.0\nHow many cases do you order this week?",
  "cached": 122.0
 },
 {
  "week": 40,
  "tier": 0,
  "system": "You are the ordering agent for one tier of a four-tier supply chain (retailer, wholesaler, distributor, factory). Each week you place one replenishment order with your supplier. Holding stock costs 0.5 per case per week; each case of backlog costs 1.0 per week. Orders take about 4 weeks to arrive. Answer with a single non-negative number (the order quantity in cases) and nothing else.",
  "user": "Week 40. You are the retailer.\nStock on hand: 11695.0 cases\nBacklog: 0.0 cases\nOrder just received from your customer: 5.0 cases\nGoods ordered but not yet received (supply line): 3200.0 cases\nYour last orders (oldest first): 1500.0, 1000.0, 1200.0, 1000.0\nHow many cases do you order this week?",
  "cached": 1500.0
 }
]''')
for c in CASES:
    body = {"model": "qwen2.5:7b", "stream": False, "think": False,
            "options": {"temperature": 0, "seed": 0, "num_predict": 16},
            "messages": [{"role": "system", "content": c["system"]}, {"role": "user", "content": c["user"]}]}
    req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    text = json.loads(urllib.request.urlopen(req, timeout=300).read())["message"]["content"]
    print("tier %d week %d | cached order %.1f | raw reply: %r" % (c["tier"], c["week"], c["cached"], text))
