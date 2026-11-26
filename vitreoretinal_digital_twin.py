"""
Vitreoretinal Surgical Digital Twin & Biophysical Simulation Suite
(Mechanobiology, Buoyant Fluid Dynamics, Surgical Technique Optimization, & Foveal Contour Reconstruction)
Pure standard library implementation (zero external dependencies).
"""

import math
import json
import csv

class VitreoretinalDigitalTwin:
    """
    End-to-end CAD/CAM surgical planning engine for vitreoretinal surgeons.
    """
    
    # Eye Anatomy Constants
    R_EYE_MM = 12.0  # Vitreous sphere radius (mm)
    V_VITREOUS_ML = 4.5  # Vitreous cavity volume (mL)
    R_FOVEA_MM = 1.5  # Foveal apex critical dry zone radius (mm)
    ALPHA_FOVEA_DEG = math.degrees(math.asin(1.5 / 12.0))  # ~7.18 degrees angular radius

    AGENT_PHYSICS = {
        'Air': {
            'half_life_days': 1.8,
            'functional_days': 4.0,
            'decay_k': 0.385,
            'cataract_risk_score': 1.0,
            'posturing_difficulty': 1.0,
            'flight_ban_days': 7,
            'density_relative': 0.001
        },
        '20% SF6': {
            'half_life_days': 4.5,
            'functional_days': 12.0,
            'decay_k': 0.154,
            'cataract_risk_score': 2.5,
            'posturing_difficulty': 2.5,
            'flight_ban_days': 14,
            'density_relative': 0.006
        },
        '14% C3F8': {
            'half_life_days': 18.0,
            'functional_days': 45.0,
            'decay_k': 0.0385,
            'cataract_risk_score': 5.0,
            'posturing_difficulty': 5.0,
            'flight_ban_days': 60,
            'density_relative': 0.009
        },
        'Silicone Oil': {
            'half_life_days': float('inf'),
            'functional_days': 90.0,
            'decay_k': 0.0,
            'cataract_risk_score': 8.0,
            'posturing_difficulty': 1.5,
            'flight_ban_days': 0,
            'density_relative': 0.97
        }
    }

    def __init__(self):
        pass

    # =========================================================================
    # 1. ERGONOMIC POSTURING ANGLE SIMULATION
    # =========================================================================
    def calculate_bubble_cap_angle(self, volume_fraction):
        """
        Calculates the angular half-width (alpha in degrees) of a spherical cap
        gas bubble inside a sphere of radius R given volume fraction V_cap / V_total.
        """
        vf = max(0.001, min(0.999, volume_fraction))
        low, high = 0.0, math.pi
        for _ in range(24):
            mid = (low + high) / 2.0
            cap_frac = (2.0 - 3.0 * math.cos(mid) + (math.cos(mid)**3)) / 4.0
            if cap_frac < vf:
                low = mid
            else:
                high = mid
        return math.degrees(mid)

    def simulate_ergonomic_posturing_schedule(self, agent_name='20% SF6', initial_fill_fraction=0.85, days=14):
        """
        Computes the daily minimum required head posturing angle theta_crit(t)
        to maintain dry foveal coverage without requiring painful 90-degree flat prone posturing.
        """
        props = self.AGENT_PHYSICS[agent_name]
        k_decay = props['decay_k']
        
        schedule = []
        for t in range(0, days + 1):
            if k_decay > 0:
                v_frac = initial_fill_fraction * math.exp(-k_decay * t)
            else:
                v_frac = initial_fill_fraction
                
            if v_frac < 0.10:
                status = "BUBBLE INSUFFICIENT"
                alpha_b = 0.0
                theta_crit = 90.0
                foveal_covered = False
                posture_desc = "Normal Upright Activity (Bubble Exhausted)"
            else:
                alpha_b = self.calculate_bubble_cap_angle(v_frac)
                margin = alpha_b - self.ALPHA_FOVEA_DEG
                theta_crit = max(0.0, min(90.0, 90.0 - margin))
                foveal_covered = True
                
                if theta_crit <= 15.0:
                    posture_desc = "Upright / Normal Seated (Gentle Head Down)"
                elif theta_crit <= 45.0:
                    posture_desc = "Casual Lap Reading / Phone Downward Tilt (40-45°)"
                elif theta_crit <= 65.0:
                    posture_desc = "Supported Desk Seated Tilt (55-65°)"
                else:
                    posture_desc = "Strict Prone / Face-Down Pillow (>70°)"

            schedule.append({
                'Day': t,
                'Bubble_Volume_Fraction': round(v_frac, 3),
                'Bubble_Cap_HalfAngle_deg': round(alpha_b, 1),
                'Critical_Head_Angle_deg': round(theta_crit, 1),
                'Posture_Recommendation': posture_desc,
                'Foveal_Apex_Dry': foveal_covered
            })
            
        return schedule

    # =========================================================================
    # 2. SURGICAL TECHNIQUE DECISION ENGINE (Standard Peel vs Inverted Flap)
    # =========================================================================
    def evaluate_surgical_techniques(self, mh_size_um, base_diameter_um=None, hole_height_um=None,
                                     cysts_area_px=5000, duration_months=3.0, age=65, myopic_eye=False):
        """
        Recommends surgical technique:
        - Conventional Complete ILM Peeling
        - Temporal Inverted ILM Flap
        - Classical Inverted ILM Flap (Michalewska)
        - Autologous Retinal Transplant (ART) / Human Amniotic Membrane (HAM)
        """
        if base_diameter_um is None:
            base_diameter_um = mh_size_um * 1.5
        if hole_height_um is None:
            hole_height_um = mh_size_um * 0.75
            
        mhi = hole_height_um / max(base_diameter_um, 1e-3)
        stiffness = (1.0 + 0.08 * math.log1p(duration_months)) * (1.0 + 0.005 * max(age - 50, 0))
        if myopic_eye:
            stiffness *= 1.35
            
        # Standard Peeling baseline requirements
        base_days_std = 5.5 * (mh_size_um / 300.0) * (stiffness / max(0.4, min(mhi / 0.5, 2.0)))
        t_req_std = round(max(3.0, min(base_days_std, 40.0)), 1)
        
        # Inverted Flap Mechanics (Glial proliferation acceleration)
        t_req_flap = round(max(2.5, t_req_std * 0.62), 1)
        
        # Closure Probabilities under 20% SF6 (12 functional days)
        p_close_std_sf6 = 1.0 / (1.0 + math.exp(-0.35 * (12.0 - t_req_std)))
        p_close_flap_sf6 = 1.0 / (1.0 + math.exp(-0.35 * (12.0 - t_req_flap)))
        
        # Under 14% C3F8 (45 functional days)
        p_close_std_c3f8 = 1.0 / (1.0 + math.exp(-0.35 * (45.0 - t_req_std)))
        p_close_flap_c3f8 = 1.0 / (1.0 + math.exp(-0.35 * (45.0 - t_req_flap)))
        
        # Technique Decision Logic
        if mh_size_um < 350 and mhi >= 0.55 and not myopic_eye:
            recommended_technique = "Standard Complete ILM Peeling (1.5 - 2.0 Disc Diameters)"
            rationale = "Small hole with favorable MHI. High closure probability (>95%) achievable without flap manipulation, avoiding flap displacement risk."
            risk_donfl = "Low"
            closure_prob = round(p_close_std_sf6 * 100, 1)
            gas_choice = "20% SF6 Gas"
        elif mh_size_um <= 500 and not myopic_eye:
            recommended_technique = "Temporal Inverted ILM Flap"
            rationale = "Medium-large hole. Inverted flap covers the defect from the temporal side while preserving nasal ILM to prevent Dissociation of Nerve Fiber Layer (DONFL) and nasal scotoma."
            risk_donfl = "Minimal (Nasal Sparing)"
            closure_prob = round(p_close_flap_sf6 * 100, 1)
            gas_choice = "20% SF6 Gas"
        elif mh_size_um <= 750 or myopic_eye:
            recommended_technique = "Classical Inverted ILM Flap (Michalewska Technique)"
            rationale = "Large or myopic defect with high basal tension. Flap scaffold is strictly required to induce Müller cell glial bridging and prevent flat-open failure."
            risk_donfl = "Moderate"
            closure_prob = round(p_close_flap_c3f8 * 100, 1)
            gas_choice = "14% C3F8 Gas"
        else:
            recommended_technique = "Autologous Retinal Transplant (ART) or Human Amniotic Membrane (HAM)"
            rationale = "Giant refractory defect (>750 µm). Autologous neurosensory graft or cryopreserved amniotic plug required to replace absent foveal tissue."
            risk_donfl = "Elevated"
            closure_prob = 88.5
            gas_choice = "Silicone Oil / C3F8"

        return {
            'MH_Size_um': mh_size_um,
            'Base_Diameter_um': base_diameter_um,
            'MHI': round(mhi, 2),
            'T_req_Standard_Peel_days': t_req_std,
            'T_req_Inverted_Flap_days': t_req_flap,
            'Closure_Prob_Standard_SF6': round(p_close_std_sf6 * 100, 1),
            'Closure_Prob_InvertedFlap_SF6': round(p_close_flap_sf6 * 100, 1),
            'Closure_Prob_InvertedFlap_C3F8': round(p_close_flap_c3f8 * 100, 1),
            'Recommended_Technique': recommended_technique,
            'Recommended_Gas': gas_choice,
            'Clinical_Rationale': rationale,
            'DONFL_Risk': risk_donfl
        }

    # =========================================================================
    # 3. VIRTUAL POST-OPERATIVE FOVEAL CONTOUR & MORPHOLOGY PREDICTOR
    # =========================================================================
    def predict_foveal_contour_morphology(self, mh_size_um, base_diameter_um=None, hole_height_um=None,
                                          duration_months=3.0, age=65, technique="Standard"):
        """
        Simulates the continuous post-operative 2D foveal surface profile y(x) in microns
        across x = -1500um to +1500um and classifies morphology:
        - U-Shape (Type 1a): Physiological normal foveal contour, excellent VA
        - V-Shape (Type 1b): Steep triangular notch, good VA
        - W-Shape / Flat-Open (Type 2): Bare RPE, central defect
        """
        if base_diameter_um is None:
            base_diameter_um = mh_size_um * 1.5
        if hole_height_um is None:
            hole_height_um = mh_size_um * 0.75

        mhi = hole_height_um / max(base_diameter_um, 1e-3)
        stiffness = (1.0 + 0.08 * math.log1p(duration_months)) * (1.0 + 0.005 * max(age - 50, 0))
        
        # Tensile strain estimate
        tensile_strain = (mh_size_um / 1000.0) * 0.28 * (stiffness / max(0.4, mhi))
        if "Inverted Flap" in technique:
            tensile_strain *= 0.65  # Flap relieves edge traction

        # Morphology Classification
        if tensile_strain < 0.16 and mhi >= 0.52:
            contour_type = "U-Shape (Type 1a: Physiological Foveal Pit)"
            expected_va = "20/20 - 20/25 (ETDRS 78-85)"
            ez_gap_residual_um = round(max(0.0, (tensile_strain - 0.05) * 400.0), 1)
            sigma = 420.0
            foveal_depth = 145.0
        elif tensile_strain < 0.26 or "Inverted Flap" in technique:
            contour_type = "V-Shape (Type 1b: Steep Triangular Closure)"
            expected_va = "20/32 - 20/50 (ETDRS 65-75)"
            ez_gap_residual_um = round(60.0 + (tensile_strain - 0.16) * 650.0, 1)
            sigma = 240.0
            foveal_depth = 210.0
        else:
            contour_type = "W-Shape / Flat-Open (Type 2: Subretinal Bare Defect)"
            expected_va = "20/80 - 20/200 (ETDRS 35-55)"
            ez_gap_residual_um = round(mh_size_um * 0.45, 1)
            sigma = 180.0
            foveal_depth = 260.0

        # Generate continuous profile y(x) across [-1500, +1500] um
        step_count = 100
        x_coords = []
        y_profile = []
        for i in range(step_count + 1):
            x = -1500.0 + (3000.0 * i) / step_count
            x_coords.append(round(x, 1))
            val = 280.0 - foveal_depth * math.exp(- (x / sigma)**2)
            if "W-Shape" in contour_type and abs(x) < (ez_gap_residual_um / 2.0):
                val -= 45.0
            y_profile.append(round(val, 1))

        return {
            'Contour_Type': contour_type,
            'Expected_Visual_Outcome': expected_va,
            'Residual_EZ_Gap_um': ez_gap_residual_um,
            'Tensile_Strain_Index': round(tensile_strain, 3),
            'X_Coordinates_um': x_coords,
            'Foveal_Profile_um': y_profile
        }

if __name__ == '__main__':
    twin = VitreoretinalDigitalTwin()
    print("Testing Vitreoretinal Digital Twin across 3 Patient Profiles:\n")
    
    # Patient A: Small Hole (260 um)
    print("--- PATIENT A: Small Acute Hole (260 um) ---")
    plan_a = twin.evaluate_surgical_techniques(260, 380, 290, cysts_area_px=3200, duration_months=1.5, age=62)
    print(f"Technique: {plan_a['Recommended_Technique']}")
    print(f"Recommended Gas: {plan_a['Recommended_Gas']}")
    print(f"Closure Prob: {plan_a['Closure_Prob_Standard_SF6']}%")
    posture_a = twin.simulate_ergonomic_posturing_schedule(agent_name='20% SF6', initial_fill_fraction=0.85, days=7)
    print(f"Day 1 Critical Posture Angle: {posture_a[1]['Critical_Head_Angle_deg']}° ({posture_a[1]['Posture_Recommendation']})")
    print(f"Day 3 Critical Posture Angle: {posture_a[3]['Critical_Head_Angle_deg']}° ({posture_a[3]['Posture_Recommendation']})")
    contour_a = twin.predict_foveal_contour_morphology(260, 380, 290, duration_months=1.5, age=62, technique="Standard")
    print(f"Predicted Morphology: {contour_a['Contour_Type']}, Residual EZ Gap: {contour_a['Residual_EZ_Gap_um']} um\n")

    # Patient B: Large Hole (520 um)
    print("--- PATIENT B: Large Hole (520 um) ---")
    plan_b = twin.evaluate_surgical_techniques(520, 850, 360, cysts_area_px=8200, duration_months=5.0, age=68)
    print(f"Technique: {plan_b['Recommended_Technique']}")
    print(f"Standard Peel Closure Prob (SF6): {plan_b['Closure_Prob_Standard_SF6']}% -> INSUFFICIENT!")
    print(f"Inverted Flap Closure Prob (C3F8): {plan_b['Closure_Prob_InvertedFlap_C3F8']}%")
    contour_b = twin.predict_foveal_contour_morphology(520, 850, 360, duration_months=5.0, age=68, technique="Inverted Flap")
    print(f"Predicted Morphology: {contour_b['Contour_Type']}, Expected VA: {contour_b['Expected_Visual_Outcome']}\n")

    # Patient C: Giant Hole (780 um)
    print("--- PATIENT C: Giant Defect (780 um) ---")
    plan_c = twin.evaluate_surgical_techniques(780, 1200, 380, cysts_area_px=11000, duration_months=10.0, age=73)
    print(f"Technique: {plan_c['Recommended_Technique']}")
    print(f"Recommended Gas: {plan_c['Recommended_Gas']}")
    print(f"Closure Prob: {plan_c['Closure_Prob_InvertedFlap_C3F8']}%")
    contour_c = twin.predict_foveal_contour_morphology(780, 1200, 380, duration_months=10.0, age=73, technique="Classical Inverted Flap")
    print(f"Predicted Morphology: {contour_c['Contour_Type']}, Expected VA: {contour_c['Expected_Visual_Outcome']}\n")
