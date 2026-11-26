"""Pre-approval validation (TRACE fix for F1). Run: python -m unittest discover tests"""

import unittest

from golden_hour_agent.agent import booking_problems, needs_owner_approval

FULL = {"customer_name": "Dana Kim", "customer_email": "dana.kim@example.com",
        "event_date": "2027-01-16", "start_time": "13:00", "duration_hours": 3,
        "location": "Huntington Beach", "guest_count": 70, "package": "The Sunrise"}


class BookingGateTests(unittest.TestCase):
    def test_complete_request_goes_to_owner(self):
        self.assertEqual(booking_problems(FULL), [])
        self.assertTrue(needs_owner_approval(reason="x", **FULL))

    def test_missing_email_never_reaches_owner(self):
        args = {**FULL, "customer_email": ""}
        self.assertIn("a valid email address", booking_problems(args))
        self.assertFalse(needs_owner_approval(**args))

    def test_zero_guests_and_blank_date(self):
        problems = booking_problems({**FULL, "guest_count": 0, "event_date": " "})
        self.assertIn("guest count", problems)
        self.assertIn("event date", problems)


if __name__ == "__main__":
    unittest.main()
