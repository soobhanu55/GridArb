variable "location" {
  type    = string
  default = "germanywestcentral"
}

variable "storage_name" {
  description = "Globally unique. It becomes the first part of the website address."
  type        = string
  default     = "gridarb"
  validation {
    condition     = can(regex("^[a-z0-9]{3,24}$", var.storage_name))
    error_message = "3 to 24 lowercase letters and digits."
  }
}

variable "image" {
  type    = string
  default = "ghcr.io/soobhanu55/gridarb-arena:latest"
}
