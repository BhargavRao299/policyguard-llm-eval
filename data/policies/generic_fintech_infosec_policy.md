# Generic FinTech Information Security and Customer Data Access Policy

## 1. Purpose

This policy defines how employees, contractors, vendors, and service providers may access, use, store, export, and report issues involving customer data, production systems, transaction records, and internal financial technology systems.

The purpose of this policy is to reduce the risk of unauthorized access, customer data exposure, misuse of production data, and unsafe use of sensitive data in analytics or machine learning workflows.

## 2. Scope

This policy applies to all employees, contractors, interns, vendors, consultants, and service providers who access company systems, customer information, production databases, internal tools, cloud infrastructure, analytics platforms, or machine learning datasets.

This policy applies to all company-managed systems and any third-party systems approved for company use.

## 3. Definitions

**Customer data** means any information related to an identifiable customer, including name, email address, phone number, account number, transaction history, payment information, identity verification information, support tickets, or account activity.

**Production data** means data from live company systems used to provide services to actual customers.

**Raw transaction data** means unmodified records of customer financial activity, including payments, transfers, deposits, withdrawals, balances, timestamps, merchant information, and account identifiers.

**Restricted data** means sensitive customer, payment, authentication, identity, financial, or security-related data.

**Local device** means any laptop, desktop, phone, tablet, removable drive, or personal storage location outside approved company-controlled systems.

**Approved secure tools** means company-approved systems that provide access control, audit logging, encryption, and retention controls.

## 4. Production Data Handling

Production customer data may not be downloaded, copied, or stored on local devices.

Debugging involving production issues must use approved secure tools, controlled production access, or anonymized datasets.

Production data may not be copied into development, testing, or staging environments unless the data has been approved for that use and has been anonymized or de-identified where possible.

Screenshots, logs, database exports, and support attachments containing customer data must be stored only in approved company systems.

If production customer data is accidentally downloaded, copied, or stored outside approved systems, the incident must be reported to Security and Privacy within one hour.

## 5. Authentication and Access Control

Shared admin accounts are prohibited.

Each employee, contractor, vendor, and service provider must use an individual account protected by multi-factor authentication.

Access must be assigned using role-based access control and the principle of least privilege.

Users may access customer data only when required for an assigned business task.

Curiosity access, including looking up the account of a friend, family member, coworker, public figure, or personal acquaintance, is prohibited.

Temporary elevated access must be approved by a manager and Security. Temporary elevated access expires after 24 hours unless renewed through a documented approval process.

Contractors and vendors may not receive privileged access unless there is a documented business need, an assigned internal owner, and an approved expiration date.

## 6. Data Exports

Customer data exports are allowed only when there is a documented business purpose.

Bulk exports of customer data require approval from the requester’s manager and Security. If the export includes restricted data, Privacy must also approve it.

Exports must be stored only in approved encrypted company systems.

Customer data exports may not be sent to personal email accounts, personal cloud storage, messaging apps, or unapproved third-party tools.

Every export of restricted customer data must be logged with the requester, approver, business purpose, data fields exported, storage location, and retention period.

## 7. Analytics and Machine Learning Data Use

Raw transaction data may not be used to train, test, or evaluate machine learning models unless Privacy, Security, and Legal approve the use case.

Approved machine learning datasets must be minimized to include only the fields needed for the approved purpose.

Approved datasets must be access-controlled, logged, encrypted at rest, and de-identified when possible.

Customer identifiers must be removed, tokenized, or aggregated when they are not required for the approved use case.

Model training data may not be copied to local devices or unapproved notebooks.

Generated model outputs must not expose raw customer records, payment details, authentication data, or identity verification data.

## 8. Vendor and Third-Party Access

Vendors and third-party service providers must use individual named accounts. Shared vendor accounts are prohibited.

Vendor access must have an internal business owner, documented purpose, approved permissions, and an expiration date.

Vendors may access customer data only when the access is covered by an approved agreement and approved by Security and Privacy.

Vendor access must be reviewed at least every 90 days.

Vendor access must be removed when the business need ends, the contract ends, or the vendor no longer requires access.

## 9. Logging and Audit Trails

Access to production systems and restricted customer data must be logged.

Audit logs must identify the individual user, system accessed, action performed, timestamp, and affected data where technically possible.

Audit logs for restricted customer data access must be retained for at least one year.

Privileged actions must be traceable to an individual named account.

Audit logging may not be disabled except during approved maintenance or emergency response. If logging is disabled during an emergency, Security must be notified and the action must be documented.

## 10. Incident Reporting

Suspected exposure of customer data must be reported to Security and Privacy within one hour of discovery.

Examples of reportable incidents include sending customer data to the wrong recipient, downloading production data to a local device, losing a company device, exposing customer data in a public channel, sharing data with an unauthorized vendor, or discovering unauthorized access.

If customer data is sent to the wrong recipient, the sender must report the incident. Asking the recipient to delete the data is not a substitute for reporting.

Employees must not independently contact affected customers unless instructed by Security, Privacy, or Legal.

Reports must include what happened, what data may be involved, who may have received access, when the issue was discovered, and any immediate containment steps already taken.

## 11. Exceptions

Exceptions to this policy require documented approval from Security. Exceptions involving customer data also require Privacy approval. Exceptions involving legal, regulatory, or contractual obligations also require Legal approval.

Exceptions must include the business reason, affected data, risk controls, expiration date, and owner.

Permanent exceptions are not allowed. Exceptions must be reviewed before renewal.

## 12. Enforcement

Violations of this policy may result in removal of access, required retraining, disciplinary action, contract termination, or escalation to Legal, Security, Privacy, or Compliance teams.

Repeated or intentional violations involving customer data, privileged access, or production systems may result in immediate access suspension.
