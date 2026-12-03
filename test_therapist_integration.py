from therapist_service import TherapyRouteAdapter

profiles = [
    {
        "name": "Jignesh",
        "profile_url": (
            "https://www.therapyroute.com/therapist/"
            "jignesh-ahir-phd-hyderabad-india"
        ),
    },
    {
        "name": "Ayesha",
        "profile_url": (
            "https://www.therapyroute.com/therapist/"
            "ayesha-hakeem-hyderabad-india"
        ),
    },
    {
        "name": "Ria",
        "profile_url": (
            "https://www.therapyroute.com/therapist/"
            "ria-gupta-hyderabad-india"
        ),
    },
]

adapter = TherapyRouteAdapter()

print("Testing therapist profile integration...")

results = adapter.enrich_profiles(profiles, delay=1.0)

for therapist in results:
    print("\n" + "=" * 50)
    print("Name:", therapist.get("name"))
    print("Profile:", therapist.get("profile_url"))

    if therapist.get("profile_enrichment_error"):
        print("ERROR:", therapist["profile_enrichment_error"])
        continue

    print("Services:", len(therapist.get("services", [])))
    print("Works with:", len(therapist.get("works_with", [])))
    print("Expertise:", len(therapist.get("area_of_expertise", [])))
    print("Qualifications:", len(therapist.get("qualifications", [])))
    print("Memberships:", len(therapist.get("memberships", [])))
    print("Service areas:", len(therapist.get("service_areas", [])))
    print("Online:", therapist.get("online_available"))
    print("In-person:", therapist.get("in_person"))

print("\nIntegration test finished.")