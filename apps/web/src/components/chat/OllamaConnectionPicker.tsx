import { memo } from "react";
import { Select, SelectButton, SelectItem, SelectPopup } from "../ui/select";

export interface OllamaConnectionOption {
  id: string;
  label: string;
  description: string;
}

export const OllamaConnectionPicker = memo(function OllamaConnectionPicker(props: {
  connections: ReadonlyArray<OllamaConnectionOption>;
  selectedConnectionId: string | null | undefined;
  disabled?: boolean;
  triggerVariant?: "default" | "ghost" | "outline";
  triggerClassName?: string;
  onConnectionChange: (connectionId: string) => void;
}) {
  if (props.connections.length <= 1) {
    return null;
  }

  const selectedConnection =
    props.connections.find((connection) => connection.id === props.selectedConnectionId) ??
    props.connections[0];

  if (!selectedConnection) {
    return null;
  }

  return (
    <Select
      value={selectedConnection.id}
      onValueChange={(value) => {
        if (!value || value === selectedConnection.id) {
          return;
        }
        props.onConnectionChange(value);
      }}
    >
      <SelectButton
        size="sm"
        variant={props.triggerVariant === "ghost" ? "ghost" : "default"}
        className={props.triggerClassName}
        disabled={props.disabled}
        aria-label="Ollama connection"
      >
        {selectedConnection.label}
      </SelectButton>
      <SelectPopup align="start" alignItemWithTrigger={false}>
        {props.connections.map((connection) => (
          <SelectItem key={connection.id} value={connection.id}>
            <div className="flex min-w-0 flex-col">
              <span className="truncate">{connection.label}</span>
              <span className="truncate text-[11px] text-muted-foreground">
                {connection.description}
              </span>
            </div>
          </SelectItem>
        ))}
      </SelectPopup>
    </Select>
  );
});
