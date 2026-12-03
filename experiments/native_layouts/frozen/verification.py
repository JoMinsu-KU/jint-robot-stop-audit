"""Independent numeric dock witness; predictions never authorize success."""
import math

def docking_witness(state):
    position=math.dist(state['amr_position_m'][:2],state['dock_target_m'][:2])
    delta=state['amr_yaw_rad']-math.pi/2
    yaw=abs(math.atan2(math.sin(delta),math.cos(delta)))
    linear=math.sqrt(sum(float(x)**2 for x in state['amr_velocity_m_s']))
    angular=math.sqrt(sum(float(x)**2 for x in state['amr_angular_rad_s']))
    return dict(position_error_m=position,yaw_error_rad=yaw,linear_speed_m_s=linear,angular_speed_rad_s=angular,
                docked=position<=.050 and yaw<=.075 and linear<=.035 and angular<=.10,
                thresholds={'position_m':.050,'yaw_rad':.075,'linear_m_s':.035,'angular_rad_s':.10})
