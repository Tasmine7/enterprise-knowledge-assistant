tickets = {
    "INC001": {
        "title": "VPN Connectivity Issue",
        "status": "Resolved",
        "owner": "IT Support Team"
    },
    "INC002": {
        "title": "Laptop Replacement Request",
        "status": "Pending Approval",
        "owner": "Asset Management Team"
    },
    "INC003": {
        "title": "Password Reset Request",
        "status": "Completed",
        "owner": "Service Desk"
    },
    "INC004": {
        "title": "Travel Reimbursement Query",
        "status": "Under Review",
        "owner": "Finance Team"
    },
    "INC005": {
        "title": "Monitor Request",
        "status": "Approved",
        "owner": "Operations Team"
    },
    "INC006": {
        "title": "Email Access Issue",
        "status": "Assigned",
        "owner": "IT Support Team"
    },
    "INC007": {
        "title": "MFA Enrollment Request",
        "status": "Completed",
        "owner": "Security Team"
    },
    "INC008": {
        "title": "Software Installation Request",
        "status": "Pending Approval",
        "owner": "IT Team"
    },
    "INC009": {
        "title": "New Employee Account Setup",
        "status": "In Progress",
        "owner": "Onboarding Team"
    },
    "INC010": {
        "title": "Phishing Email Investigation",
        "status": "Under Investigation",
        "owner": "Security Operations Center"
    },
    "INC011": {
        "title": "VPN Access Renewal",
        "status": "Completed",
        "owner": "IT Support Team"
    },
    "INC012": {
        "title": "Payroll Access Issue",
        "status": "Assigned",
        "owner": "HR Systems Team"
    },
    "INC013": {
        "title": "Email Distribution List Request",
        "status": "Resolved",
        "owner": "Messaging Team"
    },
    "INC014": {
        "title": "Laptop Performance Issue",
        "status": "In Progress",
        "owner": "Desktop Support Team"
    },
    "INC015": {
        "title": "Asset Transfer Request",
        "status": "Approved",
        "owner": "Asset Management Team"
    },
    "INC016": {
        "title": "Customer Portal Access Issue",
        "status": "Pending Investigation",
        "owner": "Application Support Team"
    },
    "INC017": {
        "title": "Security Alert Review",
        "status": "Resolved",
        "owner": "Security Team"
    },
    "INC018": {
        "title": "Printer Installation Request",
        "status": "Completed",
        "owner": "IT Infrastructure Team"
    },
    "INC019": {
        "title": "Business Travel Approval Query",
        "status": "Under Review",
        "owner": "Finance Team"
    },
    "INC020": {
        "title": "Employee Onboarding Access Request",
        "status": "Pending Approval",
        "owner": "HR Operations Team"
    }
}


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
