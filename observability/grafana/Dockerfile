FROM grafana/grafana:11.3.0

ENV GF_PATHS_PROVISIONING=/etc/grafana/provisioning
ENV PROMETHEUS_URL=http://prometheus:9090

COPY observability/grafana/provisioning /etc/grafana/provisioning
COPY observability/grafana/dashboards /var/lib/grafana/dashboards
