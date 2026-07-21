from ticket_data import tickets

def lookup_ticket(ticket_id):
    ticket = tickets.get(ticket_id.upper())

    if not ticket:
        return "Ticket not found."

    return f"""
Ticket ID: {ticket_id.upper()}
Title: {ticket['title']}
Status: {ticket['status']}
Owner: {ticket['owner']}
"""

while True:
    ticket_id = input("Enter Ticket ID: ")

    if ticket_id.lower() == "exit":
        break

    print(lookup_ticket(ticket_id))
