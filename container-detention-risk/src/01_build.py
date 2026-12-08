"""
01_build.py  -  Build the container-level analysis table for the Whale Logistics detention study.

Input : UOW_MBAS906_Full_Dataset.xlsx (sheets: Booking Level, Container Level)
Output: containers.csv  (one row per dehired container, ETA 1 Jan 2025 - 27 Jan 2026)

Run   : python 01_build.py path/to/UOW_MBAS906_Full_Dataset.xlsx
"""
import sys
import numpy as np
import pandas as pd

XLSX = sys.argv[1] if len(sys.argv) > 1 else "UOW_MBAS906_Full_Dataset.xlsx"

ct = pd.read_excel(XLSX, sheet_name="Container Level")
bk = pd.read_excel(XLSX, sheet_name="Booking Level")

# ---------- 1. Cohort ----------
# Dehired containers with a detention start date (the outcome is only defined for these)
c = ct.dropna(subset=["Dehire Date", "Detention Start Date"]).copy()
c = c[(c["ETA Date"] >= "2025-01-01") & (c["ETA Date"] <= "2026-01-27")]

# ---------- 2. Outcome ----------
c["exceed"] = (c["Dehire Date"] > c["Detention Start Date"]).astype(int)
c["overrun_days"] = (c["Dehire Date"] - c["Detention Start Date"]).dt.days.clip(lower=0)

# ---------- 3. Booking attributes (one booking row per job; first row kept where a job repeats) ----------
bcols = ["Job Number", "NAC/FAK (Sell)", "Detention Free Days (Sell)", "Shipping Line (Desensitised)",
         "Origin Port Country", "Origin Port Name", "ETD Date", "Original ETD", "Original ETA",
         "ETD Days Delayed", "Transit Time", "INCO Code", "Transport Mode"]
b = bk[bcols].drop_duplicates("Job Number", keep="first")
c = c.merge(b, on="Job Number", how="left")

# ---------- 4. Derived fields ----------
c["actual_free_days"] = (c["Detention Start Date"] - c["Available Wharf Date"]).dt.days
c["booked_free_days"] = c["Detention Free Days (Sell)"]
c["contract"] = c["NAC/FAK (Sell)"].where(c["NAC/FAK (Sell)"].isin(["NAC", "FAK"]), "Unknown")
c["port"] = c["Destination Port Name"].replace({"MOOREBANK/SYDNEY": "SYDNEY"})
c["port_grp"] = np.where(c["port"].isin(["MELBOURNE", "SYDNEY", "BRISBANE", "FREMANTLE"]), c["port"], "OTHER")
c["provider"] = c["Transport Provider (Not Linked to Other Sheets)"].fillna("Unknown")
c["customer"] = c["Customer Name (Not Linked to Other Sheets)"]
c["carrier"] = c["Shipping Line (Desensitised)"].fillna("Unknown")
c["origin_country"] = c["Origin Port Country"].fillna("Unknown")
c["size40"] = (c["NO_40s"] > 0).astype(int)
c["containers_on_job"] = c["No20FTContainers on Job"] + c["NO40FTContainers on Job"]
c["etd_delay_days"] = c["ETD Days Delayed"]
c["eta_slip_days"] = (c["ETA Date"] - c["Original ETA"]).dt.days
c["wharf_lag_days"] = (c["Available Wharf Date"] - c["ETA Date"]).dt.days
c["wharf_dow"] = c["Available Wharf Date"].dt.dayofweek
c["eta_month"] = c["ETA Date"].dt.month
c["terminal_days"] = (c["GateOutDate"] - c["Available Wharf Date"]).dt.days
c["turnaround_days"] = (c["Dehire Date"] - c["Available Wharf Date"]).dt.days

c.to_csv("containers.csv", index=False)
print("Containers:", len(c))
print("Exceeded  :", c["exceed"].sum(), f"({c['exceed'].mean():.2%})")
print("Container-days over free time:", int(c["overrun_days"].sum()))
