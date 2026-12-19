{% if evidence and evidence.available %}
【声音证据（仅为声学线索{{ "，来自情境脚本模拟" if evidence.simulated else "" }}）】
{% for o in evidence.observations %}
- {{ o }}
{% endfor %}
{% if evidence.uncertainties %}
声学层面的不确定：
{% for u in evidence.uncertainties %}
- {{ u }}
{% endfor %}
{% endif %}
{% else %}
【声音证据】无（这一轮没有录音），只能依据话语内容判断。
{% endif %}
