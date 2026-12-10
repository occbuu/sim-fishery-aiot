"""Integer five-minute clock slots for reproducible pre-dawn windows."""
def predawn_active(step,window_steps,steps_per_day=288):
    dawn=steps_per_day//4
    if not 0<=window_steps<=dawn:raise ValueError('Window must end at 06:00 and start at or after midnight')
    return dawn-window_steps<=step%steps_per_day<dawn
